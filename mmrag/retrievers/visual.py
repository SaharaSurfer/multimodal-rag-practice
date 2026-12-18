"""Visual retrieval: ColModernVBERT over page images, scored by MaxSim.

Each page JPEG is encoded by ColModernVBERT (a 250M late-interaction
vision-language encoder) into about a thousand 128-dimensional vectors: the
Idefics3 processor upscales the page to 2048 px on the long side and cuts it
into 512-px tiles plus a global view. A question becomes one vector per token.
The page score is MaxSim: for every question token take its best-matching page
vector, then sum. Only the question's document is searched. The OCR text is
not used.

The model is run through plain ``transformers``; the 768->128 projection that
sentence-transformers would apply is loaded from the checkpoint's
``1_Dense/model.safetensors``. With the prompts below this reproduces the
sentence-transformers embeddings exactly.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ..challenge import read_jsonl, write_jsonl
from ..paths import DATA_DIR, RUNS_DIR

MODEL = "ModernVBERT/colmodernvbert-merged"
REVISION = "a8b921f15ec3c8ba4264d40e1dbd7d77ea1336f0"
PAGE_PROMPT = (
    "<|begin_of_text|>User:<image>Describe the image.<end_of_utterance>\n"
    "Assistant:"
)
# Query augmentation tokens the model was trained with.
QUERY_SUFFIX = "<end_of_utterance>" * 10


class Encoder:
    def __init__(self, model_dir=None, dtype="fp32"):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        source = model_dir or MODEL
        self.processor = AutoProcessor.from_pretrained(
            source, revision=REVISION
        )
        self.model = AutoModel.from_pretrained(
            source,
            revision=REVISION,
            dtype={"fp32": torch.float32, "fp16": torch.float16}[dtype],
        )
        self.model.eval().to(self.device)
        if model_dir:
            dense = Path(model_dir) / "1_Dense" / "model.safetensors"
        else:
            from huggingface_hub import hf_hub_download

            dense = hf_hub_download(
                MODEL, "1_Dense/model.safetensors", revision=REVISION
            )
        weights = load_file(dense)
        self.proj = torch.nn.Linear(768, 128).to(self.model.dtype)
        self.proj.load_state_dict(
            {"weight": weights["linear.weight"], "bias": weights["linear.bias"]}
        )
        self.proj.to(self.device)

    def embed(self, batch):
        """Normalised 128-d vectors of every non-padding token, per input."""
        torch = self.torch
        batch = batch.to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
            vectors = torch.nn.functional.normalize(self.proj(hidden), dim=-1)
        mask = batch["attention_mask"].bool()
        return [
            v[m].float().cpu().numpy()
            for v, m in zip(vectors, mask, strict=True)
        ]

    def queries(self, texts):
        return self.embed(
            self.processor(
                text=[t + QUERY_SUFFIX for t in texts],
                padding=True,
                return_tensors="pt",
            )
        )

    def pages(self, images):
        return self.embed(
            self.processor(
                text=[PAGE_PROMPT] * len(images),
                images=[[image] for image in images],
                padding=True,
                return_tensors="pt",
            )
        )

    def peak_mib(self):
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return None


def build_index(encoder, pages, index, batch_size):
    from PIL import Image

    if batch_size <= 0 or Path(index).suffix != ".npz":
        raise ValueError(
            "Нужны положительный batch_size и имя индекса с расширением .npz"
        )
    start = time.perf_counter()
    rows = list(read_jsonl(pages))
    vectors = []
    for pos in range(0, len(rows), batch_size):
        chunk = rows[pos : pos + batch_size]
        images = []
        for r in chunk:
            with Image.open(DATA_DIR / r["image"]) as image:
                images.append(image.convert("RGB"))
        vectors.extend(v.astype(np.float16) for v in encoder.pages(images))
        if pos % (batch_size * 25) == 0:
            print(
                f"{pos + len(chunk)}/{len(rows)} pages, "
                f"{time.perf_counter() - start:.1f} s",
                flush=True,
            )
    lengths = np.array([len(v) for v in vectors])
    index = Path(index)
    index.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        index,
        vectors=np.concatenate(vectors),
        offsets=np.concatenate([[0], np.cumsum(lengths)]),
        docs=np.array([r["doc_id"] for r in rows]),
        pages=np.array([r["page_id"] for r in rows]),
    )
    return {
        "device": encoder.device,
        "dtype": str(encoder.model.dtype),
        "pages": len(rows),
        "vectors_per_page_mean": float(lengths.mean()),
        "vectors_per_page_min": int(lengths.min()),
        "vectors_per_page_max": int(lengths.max()),
        "index_bytes": index.stat().st_size,
        "seconds": time.perf_counter() - start,
        "peak_vram_mib": encoder.peak_mib(),
    }


def load_index(index, device):
    import torch

    with np.load(index) as f:
        vectors = torch.from_numpy(f["vectors"].astype(np.float32))
        return f["docs"], f["pages"], f["offsets"], vectors.to(device)


def score_question(encoder, loaded, question):
    """Page ids of the question's document (ascending) and MaxSim scores."""
    docs, pages, offsets, vectors = loaded
    ids = np.flatnonzero(docs == question["doc_id"])
    if not len(ids):
        raise ValueError(
            f"Документ отсутствует в индексе: {question['doc_id']}"
        )
    ids = ids[np.argsort(pages[ids])]
    query = encoder.torch.from_numpy(
        encoder.queries([question["question"]])[0]
    ).to(vectors.device)
    scores = np.array(
        [
            (query @ vectors[offsets[i] : offsets[i + 1]].T)
            .max(dim=1)
            .values.sum()
            .item()
            for i in ids
        ]
    )
    return pages[ids], scores


def predict(encoder, index, questions, output):
    loaded = load_index(index, encoder.device)
    predictions, latencies = [], []
    for q in read_jsonl(questions):
        start = time.perf_counter()
        page_ids, scores = score_question(encoder, loaded, q)
        best = page_ids[np.lexsort((page_ids, -scores))[:5]]
        predictions.append(
            {"question_id": q["question_id"], "page_ids": best.tolist()}
        )
        latencies.append(1000 * (time.perf_counter() - start))
    write_jsonl(output, predictions)
    return {
        "device": encoder.device,
        "questions": len(predictions),
        "search_ms": sum(latencies),
        "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_vram_mib": encoder.peak_mib(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "search"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument(
        "--index", type=Path, default=RUNS_DIR / "visual-index.npz"
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    encoder = Encoder(args.model_dir, args.dtype)
    if args.action == "index":
        stats = build_index(
            encoder, DATA_DIR / "pages.jsonl", args.index, args.batch_size
        )
    else:
        stats = predict(
            encoder,
            args.index,
            DATA_DIR / f"{args.split}.jsonl",
            args.output or RUNS_DIR / f"visual-{args.split}.jsonl",
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
