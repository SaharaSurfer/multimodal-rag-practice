"""Chunked dense retrieval: BGE over overlapping token windows of page OCR.

Every page is split into windows of ``max_tokens`` tokens (including the
[CLS]/[SEP] special tokens) that overlap by ``stride`` tokens, so no page text
is lost to truncation. Each window is embedded like a baseline page and stored
with its ``doc_id``/``page_id``. At search time the question is scored against
all windows of the given document, and window scores are aggregated into page
scores: the mean of a page's ``top_k`` best windows (``top_k=1`` is max).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ..baseline import PREFIX, Encoder
from ..challenge import read_jsonl, write_jsonl
from ..paths import DATA_DIR, RUNS_DIR


def split_pages(tokenizer, texts, max_tokens, stride):
    """Tokenise pages into overlapping windows.

    Returns the windows' input ids and, for each window, the index of its page.
    Pages with empty OCR still get one ([CLS] [SEP]) window, so every page
    stays retrievable.
    """
    if not 0 <= stride < max_tokens - 2 or max_tokens > 512:
        raise ValueError(
            "Нужно 0 <= stride < max_tokens - 2 и max_tokens <= 512"
        )
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_tokens,
        stride=stride,
        return_overflowing_tokens=True,
    )
    return encoded["input_ids"], encoded["overflow_to_sample_mapping"]


def build_index(encoder, pages, index, max_tokens, stride, batch_size):
    if batch_size <= 0 or Path(index).suffix != ".npz":
        raise ValueError(
            "Нужны положительный batch_size и имя индекса с расширением .npz"
        )
    start = time.perf_counter()
    rows = list(read_jsonl(pages))
    windows, owner = split_pages(
        encoder.tokenizer, [r["ocr_text"] for r in rows], max_tokens, stride
    )
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
    batches = []
    for pos in range(0, len(windows), batch_size):
        ids = order[pos : pos + batch_size]
        batch = encoder.tokenizer.pad(
            {"input_ids": [windows[i] for i in ids]}, return_tensors="pt"
        )
        batches.append(encoder.embed(batch))
        if pos % (batch_size * 20) == 0:
            print(
                f"{pos + len(ids)}/{len(windows)} chunks, "
                f"{time.perf_counter() - start:.1f} s",
                flush=True,
            )
    index = Path(index)
    index.parent.mkdir(exist_ok=True, parents=True)
    owner = np.asarray(owner)
    np.savez(
        index,
        vectors=np.vstack(batches)[np.argsort(order)],
        docs=np.array([r["doc_id"] for r in rows])[owner],
        pages=np.array([r["page_id"] for r in rows])[owner],
        max_tokens=max_tokens,
        stride=stride,
    )
    return {
        "device": encoder.device,
        "pages": len(rows),
        "chunks": len(windows),
        "max_tokens": max_tokens,
        "stride": stride,
        "index_bytes": index.stat().st_size,
        "seconds": time.perf_counter() - start,
        "peak_vram_mib": encoder.peak_mib(),
    }


def page_scores(pages, scores, top_k):
    """Aggregate window scores per page: mean of the page's top_k scores."""
    unique = np.unique(pages)
    result = np.empty(len(unique))
    for i, page in enumerate(unique):
        best = np.sort(scores[pages == page])[::-1][:top_k]
        result[i] = best.mean()
    return unique, result


def load_index(index):
    with np.load(index) as f:
        return f["docs"], f["pages"], f["vectors"]


def score_question(encoder, loaded, question, top_k):
    """Page ids of the question's document (ascending) and their scores."""
    if top_k <= 0:
        raise ValueError("Нужен положительный top_k")
    docs, pages, vectors = loaded
    query = encoder.encode([PREFIX + question["question"]])[0]
    ids = np.flatnonzero(docs == question["doc_id"])
    if not len(ids):
        raise ValueError(
            f"Документ отсутствует в индексе: {question['doc_id']}"
        )
    return page_scores(pages[ids], vectors[ids] @ query, top_k)


def predict(encoder, index, questions, output, top_k):
    loaded = load_index(index)
    predictions, latencies = [], []
    for q in read_jsonl(questions):
        start = time.perf_counter()
        page_ids, scores = score_question(encoder, loaded, q, top_k)
        best = page_ids[np.lexsort((page_ids, -scores))[:5]]
        predictions.append(
            {"question_id": q["question_id"], "page_ids": best.tolist()}
        )
        latencies.append(1000 * (time.perf_counter() - start))
    write_jsonl(output, predictions)
    return {
        "device": encoder.device,
        "questions": len(predictions),
        "top_k": top_k,
        "search_ms": sum(latencies),
        "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_vram_mib": encoder.peak_mib(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "search"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--index", type=Path, default=RUNS_DIR / "chunked-index.npz"
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    encoder = Encoder(args.model_dir)
    if args.action == "index":
        stats = build_index(
            encoder,
            DATA_DIR / "pages.jsonl",
            args.index,
            args.max_tokens,
            args.stride,
            args.batch_size,
        )
    else:
        stats = predict(
            encoder,
            args.index,
            DATA_DIR / f"{args.split}.jsonl",
            args.output or RUNS_DIR / f"chunked-{args.split}.jsonl",
            args.top_k,
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
