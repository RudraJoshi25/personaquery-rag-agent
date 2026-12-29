# src/api/health.py
"""
GET /health: what this instance is really serving.

It only looks at what is already loaded and never loads a model, so a probe
stays cheap and cannot itself run the instance out of memory. A missing model
or a stale FAQ cache is reported, not failed: the service still answers, just
slower or less well. Only an unusable index is a 503.
"""
from __future__ import annotations

import json

import numpy as np
from fastapi.responses import JSONResponse

from src.core.config import RAG_VECTOR_ENABLED
from src.rag import faq_cache, rerank, retrieve_custom, store


def _count_chunks_on_disk() -> int:
    """Chunk count when nothing is loaded yet. Raises if the index files are
    missing, unreadable or disagree."""
    with open(store.CHUNKS_PATH, encoding="utf-8") as f:
        n = sum(1 for line in f if json.loads(line)["text"])
    with open(store.BM25_PATH, encoding="utf-8") as f:
        sizes = {n, len(json.load(f)["tokens"])}
    if RAG_VECTOR_ENABLED:
        sizes.add(np.load(store.VECTORS_PATH, mmap_mode="r").shape[0])
    if len(sizes) != 1 or not n:
        raise ValueError(f"index files disagree: {sorted(sizes)}")
    return n


def health():
    loaded = retrieve_custom._store
    try:
        chunks = len(loaded.chunks) if loaded else _count_chunks_on_disk()
    except Exception as exc:
        return JSONResponse(status_code=503, content={
            "status": "index_unavailable", "error": type(exc).__name__})
    return {
        "status": "ok",
        "vector_enabled": RAG_VECTOR_ENABLED,
        "chunks": chunks,
        # First 12 hex digits of the SHA-256 the FAQ cache is bound to: tells
        # which index a deployed revision carries.
        "index": faq_cache.index_sha()[:12],
        # Model loaded AND passage vectors precomputed: without the vectors
        # every question re-encodes the whole index.
        "colbert_ready": bool(rerank._colbert is not None and loaded and loaded.colbert_vectors),
        **faq_cache.status(),
    }
