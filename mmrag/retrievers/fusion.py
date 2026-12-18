"""Text+image fusion over dumped per-page scores (ticket 05, levers 6 and 8).

Retrieval legs are run once and their page scores dumped; every fusion
variant is then a cheap function of the dumps, so it can be rerun in seconds
on a new image encoder.

Score dump layout (``runs/scores-<leg>-<split>.npz``, written by
``save_scores``):

- ``question_ids`` (Q,) str and ``doc_ids`` (Q,) str, in the split's order;
- ``offsets`` (Q+1,) int64: question ``i`` owns rows
  ``offsets[i]:offsets[i+1]``;
- ``page_ids`` (N,) int64: every page of the question's document (the same
  per-document scoping as ``.visual`` and ``.hybrid``), ascending;
- ``scores`` (N,) float64: the leg's score of that page, higher is better;
- ``meta`` () str: free-text description of the leg.

Rankings sort by score descending, ties to the lower ``page_id`` (as in
``mmrag.retrievers.visual`` and ``mmrag.retrievers.hybrid``).

Variants (``image`` is the image leg, ``bm25`` the BM25 leg, ``hybrid`` the
text hybrid of ticket 01, i.e. RRF k=60 of BM25 and chunked dense):

- ``image``, ``bm25``: one leg alone (references);
- ``rrf60``, ``rrf5``: RRF of image and BM25 with k=60 (ticket 02) or k=5;
- ``slot``: image top 4, then BM25's best page not among them;
- ``slot-hybrid``: the same with the text hybrid as the slot-filler;
- ``prior``: for counting questions (``COUNTING`` below), pages with a block
  of the asked type go before pages without one, image order within groups;
- ``slot-prior``: ``prior`` applied to the image ranking, then ``slot``.

Ensemble variants (ticket 05, lever 2) take a second image leg
(``--image2``) and fuse the two image legs with no fitted weight:

- ``ens-rrf60``: RRF k=60 of the two image legs;
- ``ens-z``: per-question z-score of each image leg's page scores, summed
  with equal weight (a leg with constant scores contributes zeros);
- ``ens-rrf60-slot``, ``ens-z-slot``: the ensemble ranking in place of the
  image ranking of ``slot`` (ensemble top 4, then BM25's best page not among
  them).
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..challenge import read_jsonl, write_jsonl
from ..paths import DATA_DIR, RUNS_DIR
from .hybrid import rrf

LEGS = ["visual", "bm25", "dense"]
VARIANTS = [
    "image",
    "bm25",
    "rrf60",
    "rrf5",
    "slot",
    "slot-hybrid",
    "prior",
    "slot-prior",
]
ENSEMBLE_VARIANTS = ["ens-rrf60", "ens-z", "ens-rrf60-slot", "ens-z-slot"]

# Lever 8, declared before looking at which dev questions it matches.
HOW_MANY = re.compile(r"\bhow\s+many\b", re.IGNORECASE)
TYPE_WORD = re.compile(
    r"\b(figures?|charts?|graphs?|plots?|images?|pictures?|photos?"
    r"|diagrams?|tables?)\b",
    re.IGNORECASE,
)


def save_scores(path, rows, meta=""):
    """Write a score dump; ``rows`` holds (question_id, doc_id, page_ids,
    scores) per question, page_ids ascending."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Файл уже существует: {path}")
    question_ids, doc_ids, pages, scores = [], [], [], []
    for qid, doc_id, page_ids, values in rows:
        page_ids = np.asarray(page_ids, dtype=np.int64)
        if np.any(np.diff(page_ids) <= 0) or len(page_ids) != len(values):
            raise ValueError(f"{qid}: page_ids должны возрастать")
        question_ids.append(qid)
        doc_ids.append(doc_id)
        pages.append(page_ids)
        scores.append(np.asarray(values, dtype=np.float64))
    lengths = [len(p) for p in pages]
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        path,
        question_ids=np.array(question_ids),
        doc_ids=np.array(doc_ids),
        offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        page_ids=np.concatenate(pages),
        scores=np.concatenate(scores),
        meta=np.array(meta),
    )


def load_scores(path):
    """question_id -> (doc_id, page_ids, scores)."""
    with np.load(path) as f:
        offsets, pages, scores = f["offsets"], f["page_ids"], f["scores"]
        return {
            qid: (str(doc), pages[a:b], scores[a:b])
            for qid, doc, a, b in zip(
                f["question_ids"].tolist(),
                f["doc_ids"].tolist(),
                offsets[:-1],
                offsets[1:],
                strict=True,
            )
        }


def order(page_ids, scores):
    """Page ids sorted by score descending, ties to the lower page_id."""
    return page_ids[np.lexsort((page_ids, -scores))]


def dump(leg, split, output, model_dir=None, index=None):
    questions = list(read_jsonl(DATA_DIR / f"{split}.jsonl"))
    rows = []
    if leg == "bm25":
        from .hybrid import PageBM25

        bm25 = PageBM25(DATA_DIR / "pages.jsonl")
        for q in questions:
            rows.append(
                (
                    q["question_id"],
                    q["doc_id"],
                    *bm25.score(q["doc_id"], q["question"]),
                )
            )
        meta = "hybrid.PageBM25 (BM25Okapi defaults, corpus-wide IDF)"
    elif leg == "dense":
        from ..baseline import Encoder
        from .chunked import load_index, score_question

        encoder = Encoder(model_dir)
        index = index or RUNS_DIR / "chunked-index.npz"
        loaded = load_index(index)
        for q in questions:
            rows.append(
                (
                    q["question_id"],
                    q["doc_id"],
                    *score_question(encoder, loaded, q, 2),
                )
            )
        meta = f"chunked dense, top_k=2, index {Path(index).name}"
    else:
        from . import visual

        encoder = visual.Encoder(model_dir)
        index = index or RUNS_DIR / "visual-index.npz"
        loaded = visual.load_index(index, encoder.device)
        for q in questions:
            rows.append(
                (
                    q["question_id"],
                    q["doc_id"],
                    *visual.score_question(encoder, loaded, q),
                )
            )
        meta = f"visual ColModernVBERT MaxSim, index {Path(index).name}"
    save_scores(output, rows, meta)


def page_block_types(pages=DATA_DIR / "pages.jsonl"):
    """(doc_id, page_id) -> set of block types on the page."""
    types = defaultdict(set)
    for r in read_jsonl(pages):
        types[r["doc_id"], r["page_id"]] |= {b["type"] for b in r["blocks"]}
    return types


def counting_types(question):
    """Block types a counting question asks about; empty if it is not one."""
    if not HOW_MANY.search(question):
        return set()
    words = {w.lower() for w in TYPE_WORD.findall(question)}
    return {"table" if w.startswith("table") else "image" for w in words}


def apply_prior(ranked, doc_id, wanted, block_types):
    """Stable partition: pages with a wanted block type first."""
    if not wanted:
        return ranked
    has = np.array([bool(block_types[doc_id, int(p)] & wanted) for p in ranked])
    return np.concatenate([ranked[has], ranked[~has]])


def slot(image_ranked, text_ranked, reserved=4):
    """Image top ``reserved``, then the text leg's best page not among them."""
    head = list(image_ranked[:reserved])
    rest = [p for p in text_ranked if p not in head][:1]
    return np.array(head + rest)


def fuse(variant, question, image, bm25=None, dense=None, block_types=None):
    """Top-5 page ids of one question; legs are (page_ids, scores)."""
    page_ids, image_scores = image
    for leg in (bm25, dense):
        if leg is not None and not np.array_equal(leg[0], page_ids):
            raise ValueError(f"Страницы дампов расходятся: {question}")
    image_ranked = order(page_ids, image_scores)
    if variant in ("prior", "slot-prior"):
        wanted = counting_types(question["question"])
        image_ranked = apply_prior(
            image_ranked, question["doc_id"], wanted, block_types
        )
    if variant in ("image", "prior"):
        return image_ranked[:5]
    if variant == "bm25":
        return order(page_ids, bm25[1])[:5]
    if variant in ("rrf60", "rrf5"):
        k = int(variant[3:])
        return order(page_ids, rrf(page_ids, [image_scores, bm25[1]], k))[:5]
    if variant == "slot-hybrid":
        text = rrf(page_ids, [dense[1], bm25[1]], 60)
    else:
        text = bm25[1]
    return slot(image_ranked, order(page_ids, text))


def zscore(scores):
    """Per-question standardisation; constant scores map to zeros."""
    std = scores.std()
    if std == 0:
        return np.zeros_like(scores)
    return (scores - scores.mean()) / std


def fuse_ensemble(variant, question, image, image2, bm25=None):
    """Top-5 page ids of one question from two image legs (and BM25 for
    the ``-slot`` variants); legs are (page_ids, scores)."""
    page_ids = image[0]
    for leg in (image2, bm25):
        if leg is not None and not np.array_equal(leg[0], page_ids):
            raise ValueError(f"Страницы дампов расходятся: {question}")
    if variant.startswith("ens-rrf60"):
        fused = rrf(page_ids, [image[1], image2[1]], 60)
    else:
        fused = zscore(image[1]) + zscore(image2[1])
    ranked = order(page_ids, fused)
    if variant.endswith("-slot"):
        return slot(ranked, order(page_ids, bm25[1]))
    return ranked[:5]


def run_ensemble(variant, split, image, image2, bm25, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Файл уже существует: {output}")
    questions = list(read_jsonl(DATA_DIR / f"{split}.jsonl"))
    legs = {"image": load_scores(image), "image2": load_scores(image2)}
    if variant.endswith("-slot"):
        legs["bm25"] = load_scores(bm25)
    predictions = []
    for q in questions:
        qid = q["question_id"]
        for name, scores in legs.items():
            if qid not in scores or scores[qid][0] != q["doc_id"]:
                raise ValueError(f"{name}: нет оценок для {qid}")
        top = fuse_ensemble(
            variant,
            q,
            legs["image"][qid][1:],
            legs["image2"][qid][1:],
            legs["bm25"][qid][1:] if "bm25" in legs else None,
        )
        predictions.append(
            {"question_id": qid, "page_ids": [int(p) for p in top]}
        )
    write_jsonl(output, predictions)
    return {"variant": variant, "split": split, "output": str(output)}


def run(variant, split, image, bm25, dense, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Файл уже существует: {output}")
    questions = list(read_jsonl(DATA_DIR / f"{split}.jsonl"))
    legs = {"image": load_scores(image)}
    if variant not in ("image", "prior"):
        legs["bm25"] = load_scores(bm25)
    if variant == "slot-hybrid":
        legs["dense"] = load_scores(dense)
    block_types = page_block_types() if "prior" in variant else None
    predictions, fired = [], []
    for q in questions:
        qid = q["question_id"]
        for name, scores in legs.items():
            if qid not in scores or scores[qid][0] != q["doc_id"]:
                raise ValueError(f"{name}: нет оценок для {qid}")
        top = fuse(
            variant,
            q,
            legs["image"][qid][1:],
            legs["bm25"][qid][1:] if "bm25" in legs else None,
            legs["dense"][qid][1:] if "dense" in legs else None,
            block_types,
        )
        if block_types is not None and counting_types(q["question"]):
            fired.append(qid)
        predictions.append(
            {"question_id": qid, "page_ids": [int(p) for p in top]}
        )
    write_jsonl(output, predictions)
    return {
        "variant": variant,
        "split": split,
        "output": str(output),
        "prior_fired": fired,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="action", required=True)
    d = sub.add_parser("dump", help="dump one leg's per-page scores")
    d.add_argument("leg", choices=LEGS)
    d.add_argument("--split", choices=["dev", "test"], default="dev")
    d.add_argument("--model-dir", type=Path)
    d.add_argument("--index", type=Path)
    d.add_argument("--output", type=Path)
    r = sub.add_parser("run", help="write one fusion variant's top-5 run")
    r.add_argument("variant", choices=VARIANTS + ENSEMBLE_VARIANTS)
    r.add_argument("--split", choices=["dev", "test"], default="dev")
    r.add_argument("--image", type=Path, help="image-leg dump")
    r.add_argument(
        "--image2", type=Path, help="second image-leg dump (ens-* variants)"
    )
    r.add_argument("--bm25", type=Path)
    r.add_argument("--dense", type=Path)
    r.add_argument(
        "--tag", help="inserted into the default output name, e.g. colqwen2"
    )
    r.add_argument("--output", type=Path)
    args = parser.parse_args()
    split = args.split
    if args.action == "dump":
        dump(
            args.leg,
            split,
            args.output or RUNS_DIR / f"scores-{args.leg}-{split}.npz",
            args.model_dir,
            args.index,
        )
        return
    name = "-".join(filter(None, ["fusion", args.tag, args.variant, split]))
    if args.variant in ENSEMBLE_VARIANTS:
        if args.image2 is None:
            parser.error(f"{args.variant} требует --image2")
        print(
            json.dumps(
                run_ensemble(
                    args.variant,
                    split,
                    args.image or RUNS_DIR / f"scores-visual-{split}.npz",
                    args.image2,
                    args.bm25 or RUNS_DIR / f"scores-bm25-{split}.npz",
                    args.output or RUNS_DIR / f"{name}.jsonl",
                ),
                indent=2,
            )
        )
        return
    print(
        json.dumps(
            run(
                args.variant,
                split,
                args.image or RUNS_DIR / f"scores-visual-{split}.npz",
                args.bm25 or RUNS_DIR / f"scores-bm25-{split}.npz",
                args.dense or RUNS_DIR / f"scores-dense-{split}.npz",
                args.output or RUNS_DIR / f"{name}.jsonl",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
