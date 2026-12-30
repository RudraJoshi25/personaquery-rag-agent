# src/rag/faq_cache.py
"""
Precomputed answers for the questions this bot actually gets asked.

WHY THIS EXISTS
---------------
A portfolio assistant is asked the same narrow set of things by almost
every visitor: contact details, education, skills, projects, awards, the
patent. Those answers are derived from documents that only change when
Rudra re-runs ingestion. Generating them live, per visitor, means paying
an LLM round trip (and burning free-tier quota) to reproduce an answer
that was already correct yesterday.

Precomputing them offline moves that cost to build time, where a rate
limit is harmless — the script can simply wait and retry. At request time
a hit costs a dictionary lookup plus one embedding of the question: no
network, no quota, no provider outage exposure, ~10ms instead of ~2-15s.

MATCHING
--------
Exact string match is far too brittle ("what's your email" vs "what is
your email address?" vs "how do I contact you"). Matching is therefore
semantic: the visitor's question is embedded with the SAME model used for
retrieval, and compared by cosine similarity against precomputed question
embeddings. FAQ_MIN_SIMILARITY is deliberately high (0.86) — a wrong
cached answer served confidently is far worse than a cache miss, since a
miss just falls through to the normal grounded pipeline.

Staleness is handled by binding the cache to the index that produced it:
the cache records a SHA-256 of storage/chunks.jsonl, and if the live index
hashes differently the cache is ignored. (File mtimes were used before, but
in a Docker image every file's mtime is just the checkout time.)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import RAG_STORAGE_DIR as STORAGE_DIR
from src.core.logging import log_event
from src.rag.questions import (
    asks_for_length,
    asks_for_pitch,
    is_broad,
    is_negated,
    is_pitch,
    is_two_part,
)

FAQ_PATH = Path(STORAGE_DIR) / "faq_cache.json"
CHUNKS_PATH = Path(STORAGE_DIR) / "chunks.jsonl"

FAQ_ENABLED = os.getenv("FAQ_CACHE_ENABLED", "true").lower() in {"1", "true", "yes"}
FAQ_MIN_SIMILARITY = float(os.getenv("FAQ_MIN_SIMILARITY", "0.86"))
# The entries that answer a broad question no other entry matches.
PROFILE_QUESTION = "Who is Rudra Joshi?"
PITCH_QUESTION = "Why should we hire Rudra?"
# This close, the visitor typed the saved question itself.
SAME_QUESTION = 0.95

_cache: dict[str, Any] | None = None
_index_match: bool | None = None  # None until a cache file has been read


def index_sha(path: Path | None = None) -> str:
    path = path or CHUNKS_PATH
    # LF-normalised so a CRLF checkout (git on Windows) hashes the same as Linux.
    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

_loaded = False


def status() -> dict[str, Any]:
    """For /health. Reads state only: loading may need the embedding model."""
    return {"faq_entries": len(_cache["entries"]) if _cache else 0,
            "faq_matches_index": _index_match}


def _embed_missing(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Embed entries written by hand, where no model was available. If that
    fails, serve the others rather than none."""
    missing = [e for e in entries if not e.get("embedding")]
    if not missing:
        return entries
    try:
        from src.rag.embedder import get_embedder

        for e, vec in zip(missing, get_embedder().embed([e["question"] for e in missing])):
            e["embedding"] = vec
        print(f"[faq] embedded {len(missing)} entries that had no vector", flush=True)
    except Exception as exc:
        log_event("ERROR", "faq_embed_failed", n=len(missing), error=str(exc))
    return [e for e in entries if e.get("embedding")]


def _load() -> dict[str, Any] | None:
    global _cache, _loaded, _index_match
    if _loaded:
        return _cache
    _loaded = True

    if not (FAQ_ENABLED and FAQ_PATH.exists()):
        return None

    try:
        with open(FAQ_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        print(f"[faq] could not read cache ({exc}); disabled", flush=True)
        return None

    # Refuse to serve answers generated from an older corpus.
    _index_match = data.get("index_sha") == index_sha()
    if not _index_match:
        print("[faq] cache was built from a different index; ignoring it. "
              "Re-run scripts/precompute_faq.py to refresh.", flush=True)
        return None

    entries = data["entries"] = _embed_missing(data.get("entries", []))
    if not entries:
        return None

    data["_matrix"] = np.array([e["embedding"] for e in entries], dtype="float32")
    data["_broad"] = np.array([is_broad(e["question"]) for e in entries])
    _cache = data
    print(f"[faq] loaded {len(entries)} precomputed answers", flush=True)
    return _cache


def saved_fallback(question: str) -> dict[str, Any] | None:
    """The saved pitch or profile, for a general question the model failed to
    answer. Better than quoting passages; for any other topic, None."""
    pitch = asks_for_pitch(question)
    if is_negated(question) or not (pitch or is_broad(question)):
        return None
    wanted = PITCH_QUESTION if pitch or is_pitch(question) else PROFILE_QUESTION
    data = _load()
    return next((e for e in data["entries"] if e["question"] == wanted), None) if data else None


def lookup_faq(question: str, trace_id: str | None = None) -> dict[str, Any] | None:
    """Returns the cached {answer, sources} for a semantically-equivalent
    question, or None to fall through to the live pipeline."""
    data = _load()
    if not data:
        return None

    try:
        from src.rag.cache import cached_embed
        from src.rag.embedder import get_embedder

        # Shared with retrieval, which embeds the same question on a miss.
        vec, _ = cached_embed(question, get_embedder().embed_query)
        q = np.array(vec, dtype="float32")
        q /= (np.linalg.norm(q) + 1e-12)

        sims = data["_matrix"] @ q
        # Broad questions match only broad entries, and the reverse. The
        # embedding hears the name more than the question: "Rudra" scored 0.88
        # against "Where is Rudra based?", and "who is <a co-author>" sits
        # close to "Who is Rudra Joshi?".
        broad = is_broad(question)
        sims = np.where(data["_broad"] == broad, sims, -1.0)
        best = int(np.argmax(sims))
        score = float(sims[best])
        # A saved answer covers one topic, as asked: not half of a two-part
        # question, another length, or (however close) its opposite.
        needs_model = is_two_part(question) or asks_for_length(question) or is_negated(question)
        matched = score >= FAQ_MIN_SIMILARITY and (
            not needs_model or (score >= SAME_QUESTION and not is_negated(question)))
        if broad and not matched and not needs_model:
            # However it is worded, it asks for the profile or for the pitch.
            wanted = PITCH_QUESTION if is_pitch(question) else PROFILE_QUESTION
            i = next((i for i, e in enumerate(data["entries"]) if e["question"] == wanted), None)
            if i is not None:
                best, score, matched = i, float(sims[i]), True

        if not matched:
            # Evidence for choosing FAQ_ALIASES. Never the visitor's words:
            # only how long they were and which of OUR questions came closest.
            log_event("INFO", "faq_miss", trace_id=trace_id, q_len=len(question),
                      best_score=round(score, 4), nearest=data["entries"][best]["question"])
            return None

        entry = data["entries"][best]
        log_event("INFO", "faq_cache_hit", trace_id=trace_id,
                  matched=entry["question"], similarity=round(score, 4))
        return {
            "answer": entry["answer"],
            "sources": entry.get("sources", []),
            "faq_matched": entry["question"],
            "faq_similarity": round(score, 4),
        }
    except Exception as exc:
        # Never let the cache break a request — fall through to live generation.
        log_event("WARN", "faq_cache_error", trace_id=trace_id, error=str(exc))
        return None
