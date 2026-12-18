"""Text cross-encoder reranker over page OCR (ticket 05, lever 7).

``BAAI/bge-reranker-v2-m3`` (Apache-2.0, XLM-RoBERTa large with a one-logit
classification head, no LM head) reads the pair (question, page OCR text) and
returns a relevance logit. Every page of the question's document is scored,
with no top-k cutoff, so the scores can be dumped in the layout of
``mmrag.retrievers.fusion`` and used there as a text leg
(``python -m mmrag.retrievers.fusion run slot --bm25 runs/scores-bge-dev.npz``).

The page text is ``ocr_text`` from ``pages.jsonl``, the same text
``.hybrid.PageBM25`` indexes; empty pages are scored as empty strings.
Pairs are truncated to ``max_length=1024`` tokens (the length the model was
fine-tuned at, as its maintainer recommends) by cutting the page's tail; the
question is never cut. Pairs are sorted by length before batching, so padding
is small and the result does not depend on the batch order.

``scores`` writes ``runs/scores-bge-<split>.npz`` (raw logits, higher is
better) and the reranker-only run ``runs/rerank-bge-<split>.jsonl``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..challenge import read_jsonl, write_jsonl
from ..paths import DATA_DIR, RUNS_DIR
from .fusion import order, save_scores

MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
MAX_LENGTH = 1024


class Reranker:
    def __init__(self, model_dir=None, dtype="fp16", max_length=MAX_LENGTH):
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        source = model_dir or MODEL
        revision = None if model_dir else REVISION
        self.tokenizer = AutoTokenizer.from_pretrained(
            source, revision=revision
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source,
            revision=revision,
            dtype={"fp32": torch.float32, "fp16": torch.float16}[dtype],
        )
        self.model.eval().to(self.device)

    def lengths(self, texts):
        """Token count of each text alone, without special tokens."""
        return [
            len(ids)
            for ids in self.tokenizer(texts, add_special_tokens=False)[
                "input_ids"
            ]
        ]

    def score(self, queries, texts, batch_size=16):
        """Relevance logit of each (query, text) pair, as float64."""
        torch = self.torch
        estimate = np.add(self.lengths(queries), self.lengths(texts))
        longest_first = np.argsort(-estimate, kind="stable")
        result = np.empty(len(queries))
        for pos in range(0, len(queries), batch_size):
            ids = longest_first[pos : pos + batch_size]
            batch = self.tokenizer(
                [queries[i] for i in ids],
                [texts[i] for i in ids],
                truncation="only_second",
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**batch).logits[:, 0]
            result[ids] = logits.float().cpu().numpy()
        return result

    def peak_mib(self):
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return None


def page_texts(pages=DATA_DIR / "pages.jsonl"):
    """doc_id -> (page_ids ascending, OCR texts)."""
    docs = {}
    for r in read_jsonl(pages):
        docs.setdefault(r["doc_id"], []).append((r["page_id"], r["ocr_text"]))
    return {
        doc: (np.array([p for p, _ in rows]), [t for _, t in rows])
        for doc, rows in ((d, sorted(v)) for d, v in docs.items())
    }


def dump_scores(reranker, questions, scores_out, run_out, batch_size):
    for path in (scores_out, run_out):
        if Path(path).exists():
            raise FileExistsError(f"Файл уже существует: {path}")
    docs = page_texts()
    questions = list(read_jsonl(questions))
    queries, texts, spans = [], [], []
    for q in questions:
        if q["doc_id"] not in docs:
            raise ValueError(f"Документ отсутствует: {q['doc_id']}")
        page_ids, page_text = docs[q["doc_id"]]
        spans.append((len(texts), len(texts) + len(page_ids)))
        queries.extend([q["question"]] * len(page_ids))
        texts.extend(page_text)
    start = time.perf_counter()
    scores = reranker.score(queries, texts, batch_size)
    seconds = time.perf_counter() - start
    nans = int(np.isnan(scores).sum())
    if nans:
        raise ValueError(f"{nans} оценок NaN; попробуйте --dtype fp32")
    rows, predictions = [], []
    for q, (a, b) in zip(questions, spans, strict=True):
        page_ids = docs[q["doc_id"]][0]
        rows.append((q["question_id"], q["doc_id"], page_ids, scores[a:b]))
        top = order(page_ids, scores[a:b])[:5]
        predictions.append(
            {"question_id": q["question_id"], "page_ids": top.tolist()}
        )
    dtype = str(reranker.model.dtype)
    save_scores(
        scores_out,
        rows,
        f"mmrag.retrievers.rerank {MODEL}@{REVISION[:8]}, {dtype}, "
        f"max_length={reranker.max_length}, raw logits",
    )
    write_jsonl(run_out, predictions)
    lengths = (
        np.array(reranker.lengths(texts))
        + 4
        + np.array(reranker.lengths(queries))
    )
    return {
        "device": reranker.device,
        "dtype": dtype,
        "questions": len(questions),
        "pairs": len(texts),
        "pairs_truncated": int((lengths > reranker.max_length).sum()),
        "seconds": seconds,
        "ms_per_question": 1000 * seconds / len(questions),
        "peak_vram_mib": reranker.peak_mib(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["scores"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_length <= 0:
        parser.error("--batch-size и --max-length должны быть положительными")
    reranker = Reranker(args.model_dir, args.dtype, args.max_length)
    stats = dump_scores(
        reranker,
        DATA_DIR / f"{args.split}.jsonl",
        args.scores_output or RUNS_DIR / f"scores-bge-{args.split}.npz",
        args.output or RUNS_DIR / f"rerank-bge-{args.split}.jsonl",
        args.batch_size,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
