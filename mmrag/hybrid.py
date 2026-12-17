"""Hybrid retrieval: chunked dense ranking fused with BM25 by RRF.

The dense side is ``mmrag.chunked`` (its index and top_k aggregation). BM25
(``rank_bm25.BM25Okapi``, library defaults) is built at search time over the
OCR text of every page in ``pages.jsonl``, so its IDF statistics are
corpus-wide, and a question is scored only against its document's pages.
Text is lowercased and split on ``\\w+``; question stopwords (scikit-learn's
English list) are dropped. The two page rankings are fused with Reciprocal
Rank Fusion: ``1/(k + rank_dense) + 1/(k + rank_bm25)``, with k=60.
"""

import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .baseline import Encoder
from .challenge import read_jsonl, write_jsonl
from .chunked import load_index, score_question
from .paths import DATA_DIR, RUNS_DIR
from .stopwords import ENGLISH_STOP_WORDS

METHODS = ["rrf", "bm25", "dense"]


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class PageBM25:
    """BM25 over all pages; scores a query within one document."""

    def __init__(self, pages):
        from rank_bm25 import BM25Okapi

        start = time.perf_counter()
        rows = list(read_jsonl(pages))
        self.bm25 = BM25Okapi([tokenize(r["ocr_text"]) for r in rows])
        self.docs = defaultdict(list)
        for i, r in enumerate(rows):
            self.docs[r["doc_id"]].append((r["page_id"], i))
        self.seconds = time.perf_counter() - start

    def score(self, doc_id, question):
        """Page ids of the document (ascending) and their BM25 scores."""
        if doc_id not in self.docs:
            raise ValueError(f"Документ отсутствует в pages.jsonl: {doc_id}")
        pairs = sorted(self.docs[doc_id])
        page_ids, rows = [p for p, _ in pairs], [i for _, i in pairs]
        query = [w for w in tokenize(question) if w not in ENGLISH_STOP_WORDS]
        scores = self.bm25.get_batch_scores(query, rows)
        return np.array(page_ids), np.asarray(scores, dtype=float)


def ranks(page_ids, scores):
    """1-based rank of each page; ties go to the lower page_id."""
    result = np.empty(len(page_ids), dtype=int)
    result[np.lexsort((page_ids, -scores))] = np.arange(1, len(page_ids) + 1)
    return result


def rrf(page_ids, rankings, k):
    return sum(1 / (k + ranks(page_ids, scores)) for scores in rankings)


def predict(encoder, bm25, index, questions, output, method, top_k, rrf_k):
    loaded = load_index(index)
    predictions, latencies = [], []
    for q in read_jsonl(questions):
        start = time.perf_counter()
        page_ids, lexical = bm25.score(q["doc_id"], q["question"])
        if method == "bm25":
            scores = lexical
        else:
            dense_ids, dense = score_question(encoder, loaded, q, top_k)
            if not np.array_equal(dense_ids, page_ids):
                raise ValueError(
                    f"Страницы индекса и pages.jsonl расходятся: {q['doc_id']}"
                )
            scores = (
                dense
                if method == "dense"
                else rrf(page_ids, [dense, lexical], rrf_k)
            )
        best = page_ids[np.lexsort((page_ids, -scores))[:5]]
        predictions.append(
            {"question_id": q["question_id"], "page_ids": best.tolist()}
        )
        latencies.append(1000 * (time.perf_counter() - start))
    write_jsonl(output, predictions)
    return {
        "device": encoder.device,
        "questions": len(predictions),
        "method": method,
        "top_k": top_k,
        "rrf_k": rrf_k,
        "bm25_build_s": bm25.seconds,
        "search_ms": sum(latencies),
        "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_vram_mib": encoder.peak_mib(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["search"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--index", type=Path, default=RUNS_DIR / "chunked-index.npz"
    )
    parser.add_argument("--method", choices=METHODS, default="rrf")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rrf_k < 0:
        parser.error("--rrf-k должен быть неотрицательным")
    encoder = Encoder(args.model_dir)
    bm25 = PageBM25(DATA_DIR / "pages.jsonl")
    stats = predict(
        encoder,
        bm25,
        args.index,
        DATA_DIR / f"{args.split}.jsonl",
        args.output or RUNS_DIR / f"hybrid-{args.method}-{args.split}.jsonl",
        args.method,
        args.top_k,
        args.rrf_k,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
