"""
Retrieval pipeline.

    question
      -> about the person in general?  yes -> one passage per facet of a profile
                                       no  -> hybrid search: dense + BM25, fused
      -> late-interaction (ColBERT) rerank                        (rerank.py)
      -> drop the tail that scores far below the best passage
      -> at most top_k

WHY BROAD QUESTIONS TAKE ANOTHER ROUTE
--------------------------------------
"who is rudra joshi" carries no content to search for: every document here is
about Rudra, so the name says nothing about which passage is wanted. Ranking
on it returned the passages that spell the name out (a quiz certificate, the
paper) and none that describe the person, whose text is first person or a CV
fragment. The answer then left out the degree, the experience and the summary.
Such a question is a request for a profile, so it is answered by searching for
the parts of one and taking the best passage for each.

On the visitor set's identity questions this took evidence coverage from 44%
to 100%. Tried on the same questions and dropped, because ranking got no
better: removing the name from the query, adding dense or BM25 scores to
ColBERT's, splitting two-part questions, LLM paraphrases of the question.
"""
from __future__ import annotations

import os
from typing import Any

from src.core.config import RAG_VECTOR_ENABLED, TOP_K
from src.core.logging import log_event
from src.rag.questions import is_broad
from src.rag.rerank import rerank as rerank_hits
from src.rag.store import HybridStore

RRF_K = int(os.getenv("RRF_K", "60"))

# What a profile is made of. Searches, not passages: whichever document covers
# a facet best is the one used.
PROFILE_FACETS = (
    "summary: degree, work rights and the role he is seeking",
    "Master of Computer Science degree, university",
    "work experience: developer and intern jobs",
    "overview of his main projects",
    "awards and publications: best paper",
    "about him: AI engineer building LLM systems",
    "current work as an independent AI engineer",
)

_store: HybridStore | None = None


def _get_store() -> HybridStore:
    """Loads storage/chunks.jsonl + vectors.npy + bm25.json once per process."""
    global _store
    if _store is not None:
        return _store

    from src.rag.embedder import get_embedder

    embed_dim = int(os.getenv("EMBED_DIM", "0")) or get_embedder().dim
    st = HybridStore(embed_dim=embed_dim)
    if not st.load(load_vectors=RAG_VECTOR_ENABLED):
        raise RuntimeError(
            "RAG store not found. Run ingestion to create storage/chunks.jsonl, "
            "vectors.npy, bm25.json"
        )
    _store = st
    return st


def _rrf_fuse(ranked_lists: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """
    Reciprocal Rank Fusion over any number of ranked id lists.

    RRF is used rather than score averaging because BM25 scores and cosine
    similarities live on incomparable scales, and normalising them requires
    calibration that shifts every time the corpus changes. Rank position is
    stable and needs no tuning.
    """
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def _search_one(
    store: HybridStore,
    query: str,
    cand_k: int,
    vector_enabled: bool,
) -> tuple[list[int], list[int], dict[int, float]]:
    """One query -> (vector_ranked_ids, bm25_ranked_ids, vec_scores)."""
    bm25_ranked = [doc_id for doc_id, _ in store.search_bm25(query, top_k=cand_k)]

    vec_ranked: list[int] = []
    vec_scores: dict[int, float] = {}
    if vector_enabled:
        try:
            from src.rag.cache import cached_embed
            from src.rag.embedder import get_embedder

            embedder = get_embedder()
            q_vec, _ = cached_embed(query, embedder.embed_query)
            hits = store.search_vector(q_vec, top_k=cand_k)
            vec_ranked = [doc_id for doc_id, _ in hits]
            vec_scores = {doc_id: float(s) for doc_id, s in hits}
        except Exception:
            vec_ranked = []  # BM25-only fallback

    return vec_ranked, bm25_ranked, vec_scores


def _candidates(store: HybridStore, query: str, cand_k: int, trace_id: str | None) -> list[dict[str, Any]]:
    """Hybrid search for one query: hit dicts in fused order, for the reranker."""
    vec_ranked, bm25_ranked, vec_scores = _search_one(store, query, cand_k, RAG_VECTOR_ENABLED)
    fused = _rrf_fuse([r for r in (vec_ranked, bm25_ranked) if r])
    ordered = sorted(fused, key=lambda d: fused[d], reverse=True)

    # Drop ids the chunk store doesn't have (stale entries after the corpus
    # shrinks, a partially-written index). Without this, one orphaned id raised
    # IndexError and took down EVERY query.
    n_chunks = len(store.chunks)
    valid = [d for d in ordered if 0 <= int(d) < n_chunks]
    if len(valid) != len(ordered):
        log_event("WARN", "stale_vector_ids_dropped", trace_id=trace_id,
                  dropped=len(ordered) - len(valid), n_chunks=n_chunks,
                  hint="vectors are out of sync with chunks.jsonl; re-run ingestion")

    in_vec, in_bm25 = set(vec_ranked), set(bm25_ranked)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc_id in valid:
        ch = store.chunks[int(doc_id)]
        # Identical text once. Keyed on content, not (file, page): the resume
        # holds contact, skills and projects on one page.
        key = " ".join(ch.text.split())
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "score": float(fused[doc_id]),
            "text": ch.text,
            "colbert_vec": store.colbert_vectors[int(doc_id)] if store.colbert_vectors is not None else None,
            "metadata": {
                **ch.metadata,
                "doc_id": int(doc_id),
                "vec_sim": float(vec_scores.get(doc_id, 0.0)),
                "channel": ("hybrid" if doc_id in in_vec and doc_id in in_bm25
                            else "vector" if doc_id in in_vec else "keyword"),
            },
        })
    return out


# Up to this many passages, ColBERT scores them all (about 1 ms each).
RERANK_ALL_MAX = 128

# How far down from the best passage to the middle of the pack a passage may
# fall before it is dropped, and how many are always kept.
TAIL_CUT = float(os.getenv("RAG_TAIL_CUT", "0.4"))
MIN_KEEP = 4


def _drop_tail(ranked: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """
    Keep a passage only while it scores clearly above the typical one.

    Padding every question out to top_k hands the model passages that have
    nothing to do with it, costs input tokens and invites stray citations. The
    floor is relative (between the median and the best score) because MaxSim
    grows with the length of the question.
    """
    scores = [h["colbert_score"] for h in ranked if "colbert_score" in h]
    if TAIL_CUT <= 0 or len(scores) != len(ranked) or len(ranked) <= 2 * top_k:
        return ranked[:top_k]
    median = scores[len(scores) // 2]
    floor = median + TAIL_CUT * (scores[0] - median)
    return [h for i, h in enumerate(ranked[:top_k]) if i < MIN_KEEP or h["colbert_score"] >= floor]


def _search(store: HybridStore, query: str, top_k: int, trace_id: str | None) -> list[dict[str, Any]]:
    # The reranker can only reorder what search handed it. While the index is
    # small it scores every passage, so hybrid search cannot lose one; past
    # that, search narrows the pool and has to earn its keep.
    n = len(store.chunks)
    cand_k = n if n <= RERANK_ALL_MAX else max(top_k * 4, 16)
    pool = _candidates(store, query, cand_k, trace_id)[: cand_k * 2]
    return _drop_tail(rerank_hits(query, pool, len(pool), trace_id=trace_id), top_k)


# The facets never change and neither does a loaded index, so the profile is
# searched once per index and reused.
_profile: tuple[int, list[dict[str, Any]]] | None = None


def _profile_hits(store: HybridStore, trace_id: str | None) -> list[dict[str, Any]]:
    global _profile
    if _profile is None or _profile[0] != id(store):
        hits: dict[int, dict[str, Any]] = {}
        for facet in PROFILE_FACETS:
            for h in _search(store, facet, MIN_KEEP, trace_id):
                if h["metadata"]["doc_id"] not in hits:
                    hits[h["metadata"]["doc_id"]] = h
                    break
        _profile = (id(store), list(hits.values()))
    return _profile[1]


def retrieve(
    question: str,
    top_k: int = TOP_K,
    trace_id: str | None = None,
) -> list[dict[str, Any]]:
    store = _get_store()
    broad = is_broad(question)
    hits = _profile_hits(store, trace_id)[:top_k] if broad else _search(store, question, top_k, trace_id)
    log_event("INFO", "retrieved", trace_id=trace_id, broad=broad, n=len(hits))
    return hits


def make_context_pack(
    hits: list[dict[str, Any]],
    max_chars: int = 12000,
    source_ids: list[int] | None = None,
) -> str:
    """Context block handed to the LLM, with citable source identifiers."""
    blocks = []
    total = 0
    for idx, h in enumerate(hits):
        m = h["metadata"]
        file_name = m.get("file_name", "unknown")
        page = m.get("page_label", "?")
        section = m.get("section") or "Document"

        if source_ids and idx < len(source_ids):
            header = f"[SOURCE {source_ids[idx]}] {file_name} | p.{page} | {section}"
        else:
            header = f"[{file_name} | p.{page} | {section}]"

        block = header + "\n" + h["text"]
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)

    return "\n\n---\n\n".join(blocks)
