"""Visual retrieval: ColQwen2 v1.0 over page images, scored by MaxSim.

A drop-in sibling of ``.visual`` (ColModernVBERT) with a stronger
encoder. ColQwen2 is Qwen2-VL-2B with a 1536->128 projection, run through the
native ``transformers`` classes ``ColQwen2ForRetrieval`` / ``ColQwen2Processor``
(no colpali-engine, no sentence-transformers). Each page JPEG keeps its aspect
ratio: the Qwen2-VL processor rounds both sides to multiples of 28 px and caps
the area at 768 merged patches (602,112 px), so 612x792 pages are encoded at
native resolution (~616 image tokens) and larger pages are downscaled. A
question becomes "Query: <question>" plus ten pad tokens, one vector per token.
The page score is MaxSim, as in ``.visual``; only the question's document
is searched and the OCR text is not used.

Index layout, MaxSim scoring and the search loop are imported from
``.visual``; only the encoder differs. ``scores`` dumps the MaxSim score
of every page of the question's document (see ``dump_scores``) so that fusion
experiments can be rerun without the GPU.

The T4 has no bf16, so the model runs in fp16 (default) or fp32 with SDPA
attention; FlashAttention-2 is never requested.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..challenge import read_jsonl
from ..paths import DATA_DIR, RUNS_DIR
from .visual import build_index, load_index, predict, score_question

MODEL = "vidore/colqwen2-v1.0-hf"
REVISION = "ddc07d2317c80f75fc742b7362ee9ad1912908f9"


class Encoder:
    """Same interface as ``.visual.Encoder``: ``pages``, ``queries``."""

    def __init__(self, model_dir=None, dtype="fp16", device=None):
        import torch
        from transformers import ColQwen2ForRetrieval, ColQwen2Processor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        source = model_dir or MODEL
        revision = None if model_dir else REVISION
        self.processor = ColQwen2Processor.from_pretrained(
            source, revision=revision
        )
        self.model = ColQwen2ForRetrieval.from_pretrained(
            source,
            revision=revision,
            dtype={"fp32": torch.float32, "fp16": torch.float16}[dtype],
            attn_implementation="sdpa",
        )
        self.model.eval().to(self.device)

    def embed(self, batch):
        """Normalised 128-d vectors of every non-padding token, per input."""
        torch = self.torch
        batch = batch.to(self.device)
        with torch.inference_mode():
            vectors = self.model(**batch).embeddings
        if not torch.isfinite(vectors).all():
            raise FloatingPointError(
                f"Non-finite embeddings in {self.model.dtype}; use --dtype fp32"
            )
        mask = batch["attention_mask"].bool()
        return [
            v[m].float().cpu().numpy()
            for v, m in zip(vectors, mask, strict=True)
        ]

    def queries(self, texts):
        return self.embed(self.processor(text=list(texts)))

    def pages(self, images):
        return self.embed(self.processor(images=list(images)))

    def peak_mib(self):
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return None


def dump_scores(encoder, index, questions, output):
    """Save MaxSim scores of all pages of each question's document.

    Same layout as the dumps of ``.fusion`` (``runs/scores-*.npz``), so
    a fusion variant can take this file as its image leg:

    - ``question_ids`` (Q,) str and ``doc_ids`` (Q,) str, in file order;
    - ``offsets`` (Q+1,) int64: question ``i`` owns rows
      ``offsets[i]:offsets[i+1]``;
    - ``page_ids`` (N,) int64: every page of the question's document,
      ascending;
    - ``scores`` (N,) float64: MaxSim score of that page, higher is better;
    - ``meta`` () str: description of the leg.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Файл уже существует: {output}")
    loaded = load_index(index, encoder.device)
    qids, docs, page_ids, scores, lengths = [], [], [], [], []
    for q in read_jsonl(questions):
        ids, s = score_question(encoder, loaded, q)
        qids.append(q["question_id"])
        docs.append(q["doc_id"])
        page_ids.append(ids.astype(np.int64))
        scores.append(s.astype(np.float64))
        lengths.append(len(ids))
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        output,
        question_ids=np.array(qids),
        doc_ids=np.array(docs),
        offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        page_ids=np.concatenate(page_ids),
        scores=np.concatenate(scores),
        meta=np.array(
            f"mmrag.retrievers.colqwen ColQwen2 MaxSim, {encoder.model.dtype}, "
            f"index {Path(index).name}"
        ),
    )
    return {"questions": len(qids), "rows": int(sum(lengths))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "search", "scores"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument(
        "--index", type=Path, default=RUNS_DIR / "colqwen2-index.npz"
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    encoder = Encoder(args.model_dir, args.dtype)
    questions = DATA_DIR / f"{args.split}.jsonl"
    if args.action == "index":
        stats = build_index(
            encoder, DATA_DIR / "pages.jsonl", args.index, args.batch_size
        )
    elif args.action == "search":
        stats = predict(
            encoder,
            args.index,
            questions,
            args.output or RUNS_DIR / f"colqwen2-{args.split}.jsonl",
        )
    else:
        stats = dump_scores(
            encoder,
            args.index,
            questions,
            args.output or RUNS_DIR / f"colqwen2-scores-{args.split}.npz",
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
