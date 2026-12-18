"""Retrievers, fusion and rerankers, in the order they were tried.

- ``baseline``: the course baseline, BGE over whole-page OCR;
- ``chunked``: dense retrieval over OCR chunks, aggregated per page;
- ``hybrid``: page-level BM25 and its RRF with ``chunked``;
- ``visual``: ColModernVBERT late interaction over page images;
- ``colqwen``: ColQwen2 v1.0, same index and scoring as ``visual``;
- ``fusion``: score dumps and parameter-free fusion of the legs above;
- ``rerank``: bge-reranker-v2-m3 text cross-encoder over OCR;
- ``rerank_vlm``: Nemotron-3.5-Rerank-1B over page image and OCR. Its
  ``--pool all`` / ``full`` mode is the submitted configuration.
"""
