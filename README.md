# Multimodal page retrieval

Given an English question and the ID of a document, return the five pages of that document most likely to contain the answer, best first. Documents are stored as page images with OCR text. Nothing is generated: the output is a ranked list of page numbers.

The final solution scores **every page** of the question's document with [`nvidia/Nemotron-3.5-Rerank-1B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16), a multimodal cross-encoder that reads the question together with the page image and its OCR text. The five highest-scoring pages are the answer. There is no index: all the work happens at query time.

| Split | Questions | Recall@5 | nDCG@5 | MRR@5 | AllEvidence@5 |
|---|---:|---:|---:|---:|---:|
| dev | 40 | 0.947 | 0.877 | 0.872 | 0.900 |
| test | 100 | 0.960 | 0.896 | 0.875 | 0.960 |

Test numbers come from the evaluation server, test labels are not public.

## Requirements

**Hardware.** An NVIDIA GPU with at least 4 GB of memory, the final solution peaks at 3.2 GB. Everything was developed on an RTX 3070 Laptop (8 GB) and sized to fit a single T4 (16 GB). Without CUDA the code falls back to the CPU, which works but is far too slow for the rerankers.

**Software.**

- Linux with an NVIDIA driver recent enough for CUDA 13.
- Python 3.12 (3.13 is allowed by `pyproject.toml` but untested).
- [Poetry](https://python-poetry.org/) 2.x.
- About 6 GB of disk for the Python environment, plus model weights.

## Setup

### Install the project

```bash
git clone git@github.com:SaharaSurfer/multimodal-rag-practice.git
cd multimodal-rag-practice
poetry install
eval "$(poetry env activate)"   # or prefix every command with `poetry run`
```

With [Nix](https://nixos.org/) and [devenv](https://devenv.sh/), `devenv shell` (or `direnv allow`) replaces this step.

### Model weights

Weights are downloaded from Hugging Face on first use, pinned to the revisions in the code, and cached in `~/.cache/huggingface`. To run offline, download a model beforehand and pass its directory with `--model-dir`.

## Running the solution

```bash
# dev: score every page, write the top 5, evaluate
python -m mmrag.retrievers.rerank_vlm scores --split dev --pool all
python -m mmrag.retrievers.rerank_vlm run full --split dev
python -m mmrag.evaluate runs/rerank-nemotron-full-dev.jsonl

# test: the same two steps, then check the prediction format
python -m mmrag.retrievers.rerank_vlm scores --split test --pool all
python -m mmrag.retrievers.rerank_vlm run full --split test
python -m mmrag.submit --check runs/rerank-nemotron-full-test.jsonl
```

`scores` writes the raw scores of every (question, page) pair to `runs/scores-nemotron-full-<split>.npz`, `run full` turns them into `runs/rerank-nemotron-full-<split>.jsonl`, the predictions. The test file is the one to submit.

On the RTX 3070 Laptop, `scores` takes about 5 minutes for dev (1,172 pairs) and 21 minutes for test (4,117 pairs), in fp16 with batch size 1. Longer documents take longer: the slowest test question takes about 36 s.

### Options

- `--dtype fp32` runs the model in full precision (about 6.4 GB of GPU memory, about three times slower).
- `--mode image` or `--mode text` gives the reranker only the page image or only the OCR text. Pass the same `--mode` to `run` as well: the files get an `-image` or `-text` suffix.
- `--pool 10` (with `run pool10`) reranks only the union of the ColModernVBERT and BM25 top-10 pages.

## Evaluation

`python -m mmrag.evaluate <predictions.jsonl>` validates a prediction file against `data/dev.jsonl` and prints the metrics, overall and per question category:

- **Recall@5**: the share of a question's relevant pages found in the top 5, averaged over questions (the main metric).
- **nDCG@5**: binary relevance, discount `1/log2(rank + 1)`.
- **MRR@5**: reciprocal rank of the first relevant page, 0 if none.
- **AllEvidence@5**: the share of questions with every relevant page found.

`python -m mmrag.submit --check <file>` checks that a test prediction file has exactly one valid line per test question. Without `--check` it uploads the file to the evaluation server, which needs `CHALLENGE_URL` and `CHALLENGE_KEY` in `.env` (see `.env.example`).

## Other configurations

Every configuration tried along the way can be rerun. Each command defaults to `--split dev`, pass `--split test` for test. Outputs go to `runs/`.

| Configuration | dev Recall@5 | Commands |
|---|---:|---|
| BGE over page OCR (baseline) | 0.738 | `retrievers.baseline index`, then `retrievers.baseline search` |
| Chunked BGE, 128/32, top-2 | 0.793 | `retrievers.chunked index`, then `retrievers.chunked search` |
| BM25 | 0.826 | `retrievers.hybrid search --method bm25` (needs the chunked index) |
| RRF of chunked BGE and BM25 | 0.838 | `retrievers.hybrid search` (needs the chunked index) |
| ColQwen2 v1.0 | 0.839 | `retrievers.colqwen index`, then `retrievers.colqwen search` |
| bge-reranker-v2-m3, every page | 0.867 | `retrievers.rerank scores` |
| ColModernVBERT | 0.880 | `retrievers.visual index`, then `retrievers.visual search` |
| ColModernVBERT top 4 + best BM25 page | 0.913 | `retrievers.visual index`, `retrievers.fusion dump visual`, `retrievers.fusion dump bm25`, then `retrievers.fusion run slot` |
| ColModernVBERT top 4 + best bge page | 0.922 | as above, plus `retrievers.rerank scores`, then `retrievers.fusion run slot --bm25 runs/scores-bge-dev.npz --tag bge` |
| Nemotron over the ColModernVBERT + BM25 top-10 pool | 0.952 | `retrievers.visual index` and the two `fusion dump` commands, then `retrievers.rerank_vlm scores --pool 10` and `retrievers.rerank_vlm run pool10` |
| **Nemotron over every page** | **0.947** | see [Running the solution](#running-the-solution) |

The pool variant scores slightly higher on dev, but every-page reranking was chosen because test documents are longer (median 37 pages against 20 on dev), and it scored 0.960 on test against 0.915 for the pool.

## Data

The corpus has 927 pages from 25 documents. Dev and test use different documents. Each split has an equal number of questions in four categories: `text`, `table`, `visual` (charts, diagrams, images) and `multi` (several pages or kinds of evidence). Dev has 40 questions, test 100.

All files are JSONL, one UTF-8 object per line:

- `data/pages.jsonl`: `doc_id`, `page_id` (0-based within the document), `image` (path relative to `data/`), `ocr_text` (empty on a few pages) and `blocks`, the OCR layout blocks with `type`, `text`, `bbox = [x0, y0, x1, y1]` and `page_size = [width, height]` (origin at the top left).
- `data/dev.jsonl`: `question_id`, `doc_id`, `question`, `category` and `relevant`, the list of relevant page IDs.
- `data/test.jsonl`: `question_id`, `doc_id` and `question` only.

A prediction file has one line per question with exactly five distinct page IDs of that question's document (all of them if it has fewer than five), best first:

```json
{"question_id": "dev-001", "page_ids": [7, 2, 10, 0, 3]}
```
