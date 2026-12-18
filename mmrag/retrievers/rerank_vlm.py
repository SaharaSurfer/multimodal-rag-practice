"""Multimodal cross-encoder reranker over a fused candidate pool (ticket 05,
lever 5).

``nvidia/Nemotron-3.5-Rerank-1B-BF16`` (OpenMDW-1.1) is a Pixtral vision
encoder plus a bidirectional Ministral3 tower; the relevance score is a linear
head (2048 -> 1, no bias) on the masked mean of the last hidden states. It
reads no LM logits and generates nothing. The repository's ``model.py``
(``trust_remote_code``, pinned at ``REVISION``) is 30 lines that import only
torch and transformers.

Input format follows the model card: the chat template's ``query`` /
``document`` roles, with the page image and the page's ``ocr_text`` (the text
``.rerank`` and ``.hybrid.PageBM25`` use) as the document. The
template puts ``[IMG]`` first and the text after ``passage:``.

Inputs come from the checkpoint's own ``PixtralProcessor`` (it needs
torchvision): bicubic resize to a multiple of 28 px, longest edge at most
1,120 px, and the ``[IMG]`` / ``[IMG_BREAK]`` / ``[IMG_END]`` expansion.

One deviation from the card's code path, forced by the T4: the card runs
FlashAttention-2 in bf16 and the T4 has neither, so we use ``sdpa``.
``Ministral3Attention`` hard-codes ``is_causal = True`` and an unpadded pair
gets no mask, so attention is bidirectional only because transformers 5.27's
forward wrapper (``utils/generic.py``) passes the config's
``is_causal=False`` down as a kwarg. Checked: changing the last token changes
the prefix's hidden states, and the card's example scores reproduce in bf16
to 0.01 (forced causal attention is 0.2 off). ``Reranker`` also sets
``is_causal = False`` on every language-model attention module, so a version
that stops passing the kwarg still runs bidirectionally.

The head is computed outside ``model.py``'s ``forward`` with identical
maths (masked mean of the last hidden states, then the bias-free linear
score) but in fp32: ``model.py`` pools in the model dtype, and that sum
overflows to ``inf`` in fp16 on pages with many tokens (landscape pages,
test document d007), although every hidden state is finite.

Pairs are scored one at a time (batch 1, no padding, no truncation: the
longest page plus image stays far below the 32,768-token context).

Precision: ``--dtype fp16`` (default, the T4 path) with the fp32 head agrees
with fp32 on the whole dev pool (see ticket 05 notes); ``fp32`` also fits a
T4 (about 6.4 GB peak) and is about 3x slower. The weights go straight to
the device through ``device_map`` (``accelerate``).

Candidate pool (fixed before looking at results): per question, the union of
the ColModernVBERT top 10 (``runs/scores-visual-<split>.npz``) and the BM25
top 10 (``runs/scores-bm25-<split>.npz``). Only pool pages appear in the
score dump ``runs/scores-nemotron-pool10[-<mode>]-<split>.npz``; it is in the
``mmrag.retrievers.fusion`` layout but is *not* a full-document leg.

Variants written by ``run`` (top 5 per question):

- ``pool10``: the pool ranked by the reranker;
- ``pool5``: the same scores restricted to the union of the two top-5 lists;
- ``slot``: ColModernVBERT top 4, then the reranker's best pool page not
  among them.

``--pool all`` drops the pool: every page of the question's document is
scored (``runs/scores-nemotron-full[-<mode>]-<split>.npz``) and the ``full``
variant ranks them all. It has no cutoff parameter, needs no retriever output
and costs about 2.7x more pairs (5,289 against 1,925 for dev + test). This is
the submitted configuration:

    python -m mmrag.retrievers.rerank_vlm scores --split test --pool all
    python -m mmrag.retrievers.rerank_vlm run full --split test
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..challenge import read_jsonl, write_jsonl
from ..paths import DATA_DIR, RUNS_DIR
from .fusion import load_scores, order, save_scores, slot

MODEL = "nvidia/Nemotron-3.5-Rerank-1B-BF16"
REVISION = "d92998e5f2759b9668c592dc1a7bd41fc8448ef6"
MODES = ["image+text", "image", "text"]
VARIANTS = ["pool10", "pool5", "slot", "full"]
POOLS = ["10", "all"]
POOL_K = 10
DTYPES = ["fp16", "fp32", "bf16"]  # bf16 only for reproducing the card
BIDIRECTIONAL = True


class Inputs:
    """The checkpoint's processor applied to one (query, document) pair."""

    def __init__(self, source, revision):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            source, revision=revision
        )

    def __call__(self, query, text=None, image=None):
        content = []
        if text is not None:
            content.append({"type": "text", "text": text})
        if image is not None:
            content.append({"type": "image", "image": image})
        return self.processor.apply_chat_template(
            [
                {"role": "query", "content": [{"type": "text", "text": query}]},
                {"role": "document", "content": content},
            ],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )


class Reranker:
    def __init__(self, model_dir=None, dtype="fp16", device=None):
        import torch
        from transformers import AutoModelForSequenceClassification

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        source = model_dir or MODEL
        revision = None if model_dir else REVISION
        self.inputs = Inputs(source, revision)
        target = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[dtype]
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source,
            revision=revision,
            trust_remote_code=True,
            dtype=target,
            attn_implementation="sdpa",
            device_map=self.device,
            # With a device_map transformers swaps in Triton kernels from the
            # Hub by default; keep the plain PyTorch modules the checks ran on.
            use_kernels=False,
        ).eval()
        # The scoring head runs in fp32 (see the module docstring).
        self.model.score.float()
        self.model.config.dtype = target
        self.dtype = target
        self.set_bidirectional(BIDIRECTIONAL)

    def set_bidirectional(self, on):
        modules = [
            m
            for m in self.model.modules()
            if type(m).__name__ == "Ministral3Attention"
        ]
        if not modules:
            raise RuntimeError("не найдены модули внимания Ministral3")
        for m in modules:
            m.is_causal = not on

    def score_one(self, query, text=None, image=None):
        """Relevance logit of one (query, document) pair and its length."""
        torch = self.torch
        batch = self.inputs(query, text, image)
        n_tokens = int(batch["input_ids"].shape[1])
        batch = {k: v.to(self.device) for k, v in batch.items()}
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            # The remote head (model.py), with the masked-mean pooling done in
            # fp32: model.py sums up to ~4.5k hidden states of |h| up to ~6e3
            # in the model dtype before casting, which overflows fp16 to inf.
            hidden = self.model.model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"][..., None].float()
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            logit = (pooled @ self.model.score.weight.float().T).item()
        return logit, n_tokens

    def peak_mib(self):
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return None


def candidate_pool(image, bm25, k=POOL_K):
    """Union of the image top ``k`` and the BM25 top ``k`` (ascending)."""
    pages = set(order(*image)[:k].tolist()) | set(order(*bm25)[:k].tolist())
    return np.array(sorted(pages), dtype=np.int64)


def retriever_legs(split):
    """ColModernVBERT and BM25 score dumps: qid -> (page_ids, scores)."""
    return tuple(
        {q: leg[1:] for q, leg in load_scores(path).items()}
        for path in (
            RUNS_DIR / f"scores-visual-{split}.npz",
            RUNS_DIR / f"scores-bm25-{split}.npz",
        )
    )


def candidates(questions, k, legs=None):
    """qid -> ascending page ids to score.

    ``k=None`` is every page of the question's document and needs no
    retriever; otherwise ``legs`` (see ``retriever_legs``) give the pool.
    """
    if k is None:
        by_doc = {}
        for doc_id, page_id in page_rows():
            by_doc.setdefault(doc_id, []).append(page_id)
        return {
            q["question_id"]: np.array(
                sorted(by_doc[q["doc_id"]]), dtype=np.int64
            )
            for q in questions
        }
    image, bm25 = legs
    return {
        q["question_id"]: candidate_pool(
            image[q["question_id"]], bm25[q["question_id"]], k
        )
        for q in questions
    }


def page_rows(pages=DATA_DIR / "pages.jsonl"):
    """(doc_id, page_id) -> (image path, OCR text)."""
    return {
        (r["doc_id"], r["page_id"]): (DATA_DIR / r["image"], r["ocr_text"])
        for r in read_jsonl(pages)
    }


def document(row, mode):
    from PIL import Image

    path, text = row
    image = None
    if mode != "text":
        with Image.open(path) as im:
            image = im.convert("RGB")
    return (None if mode == "image" else text), image


def dump_scores(reranker, split, mode, output, k=POOL_K, log_every=50):
    if Path(output).exists():
        raise FileExistsError(f"Файл уже существует: {output}")
    questions = list(read_jsonl(DATA_DIR / f"{split}.jsonl"))
    pools = candidates(
        questions, k, None if k is None else retriever_legs(split)
    )
    pages = page_rows()
    rows, lengths, done = [], [], 0
    total = sum(len(pool) for pool in pools.values())
    start = time.perf_counter()
    for q in questions:
        qid = q["question_id"]
        pool = pools[qid]
        scores = []
        for page in pool.tolist():
            text, img = document(pages[q["doc_id"], page], mode)
            logit, n = reranker.score_one(q["question"], text, img)
            if not np.isfinite(logit):
                raise ValueError(f"{qid}/{page}: оценка {logit}")
            scores.append(logit)
            lengths.append(n)
            done += 1
            if done % log_every == 0:
                print(
                    f"{done}/{total} pairs, "
                    f"{time.perf_counter() - start:.1f} s",
                    flush=True,
                )
        rows.append((qid, q["doc_id"], pool, scores))
    seconds = time.perf_counter() - start
    dtype = str(reranker.dtype)
    save_scores(
        output,
        rows,
        f"mmrag.retrievers.rerank_vlm {MODEL}@{REVISION[:8]}, {dtype}, sdpa "
        f"bidirectional={BIDIRECTIONAL}, mode={mode}, raw logits; "
        + (
            "every page of the document"
            if k is None
            else f"ONLY pool pages (union of ColModernVBERT top {k} and "
            f"BM25 top {k}) are present per question"
        ),
    )
    return {
        "split": split,
        "mode": mode,
        "dtype": dtype,
        "questions": len(questions),
        "pairs": done,
        "seconds": seconds,
        "s_per_pair": seconds / done,
        "tokens_mean": float(np.mean(lengths)),
        "tokens_max": int(np.max(lengths)),
        "peak_vram_mib": reranker.peak_mib(),
    }


def top5(variant, image, bm25, rerank):
    """Top-5 page ids of one question; legs are (page_ids, scores)."""
    pool_pages, pool_scores = rerank
    if variant == "slot":
        return slot(order(*image), order(pool_pages, pool_scores))
    if variant == "pool5":
        keep = np.isin(pool_pages, candidate_pool(image, bm25, 5))
        pool_pages, pool_scores = pool_pages[keep], pool_scores[keep]
    return order(pool_pages, pool_scores)[:5]


def run(variant, split, scores, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Файл уже существует: {output}")
    questions = list(read_jsonl(DATA_DIR / f"{split}.jsonl"))
    full = variant == "full"
    image, bm25 = (None, None) if full else retriever_legs(split)
    pools = candidates(
        questions, None if full else POOL_K, None if full else (image, bm25)
    )
    rerank = load_scores(scores)
    predictions = []
    for q in questions:
        qid = q["question_id"]
        if qid not in rerank or rerank[qid][0] != q["doc_id"]:
            raise ValueError(f"нет оценок для {qid}")
        if not np.array_equal(rerank[qid][1], pools[qid]):
            raise ValueError(f"{qid}: страницы дампа не совпадают с пулом")
        if full:
            top = order(*rerank[qid][1:])[:5]
        else:
            top = top5(variant, image[qid], bm25[qid], rerank[qid][1:])
        predictions.append({"question_id": qid, "page_ids": top.tolist()})
    write_jsonl(output, predictions)
    return {"variant": variant, "split": split, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("scores", help="score the candidate pool")
    s.add_argument("--split", choices=["dev", "test"], default="dev")
    s.add_argument("--mode", choices=MODES, default="image+text")
    s.add_argument("--dtype", choices=DTYPES, default="fp16")
    s.add_argument("--pool", choices=POOLS, default="10")
    s.add_argument("--model-dir", type=Path)
    s.add_argument("--output", type=Path)
    r = sub.add_parser("run", help="write one variant's top-5 run")
    r.add_argument("variant", choices=VARIANTS)
    r.add_argument("--split", choices=["dev", "test"], default="dev")
    r.add_argument("--mode", choices=MODES, default="image+text")
    r.add_argument("--scores", type=Path)
    r.add_argument("--output", type=Path)
    args = parser.parse_args()
    suffix = "" if args.mode == "image+text" else f"-{args.mode}"
    full = (
        args.pool == "all"
        if args.action == "scores"
        else args.variant == "full"
    )
    default_scores = (
        RUNS_DIR / f"scores-nemotron-{'full' if full else 'pool10'}{suffix}-"
        f"{args.split}.npz"
    )
    if args.action == "scores":
        reranker = Reranker(args.model_dir, args.dtype)
        stats = dump_scores(
            reranker,
            args.split,
            args.mode,
            args.output or default_scores,
            None if full else POOL_K,
        )
    else:
        stats = run(
            args.variant,
            args.split,
            args.scores or default_scores,
            args.output
            or RUNS_DIR
            / f"rerank-nemotron-{args.variant}{suffix}-{args.split}.jsonl",
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
