# src/rag/rag.py
from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from typing import Any

from src.core.config import INJECTION_GUARD_ENABLED, TOP_K
from src.core.latency import record_latency
from src.core.logging import log_event, new_trace_id
from src.rag.cache import get_response_cache, response_key
from src.rag.citations import cited_ids, clean_citations
from src.rag.faq_cache import lookup_faq, saved_fallback
from src.rag.guardrails import check_question
from src.rag.llm import LLMResult
from src.rag.llm import answer as generate
from src.rag.retrieve_custom import make_context_pack, retrieve

# Longest a visitor waits for a whole answer, retrieval and retries included.
# Past it they get the cited source text instead (the site gives up at 60s).
ANSWER_DEADLINE_S = float(os.getenv("ANSWER_DEADLINE_S", "25"))

# The one uncited answer a visitor may see. Fixed text, because anything the
# model adds after it is unsupported ("Not stated in the documents, but yes, he
# accepts the offer" used to pass).
REFUSAL = "Not stated in the documents."
# An answer that OPENS by saying so: "The passages do not show that he worked at
# Google." Further in, it may qualify a right answer that lost its citations.
_REFUSAL_RE = re.compile(
    r"^[\"'\u201c\s-]*(?:no,? )?(?:(?:this|that|it) is )?"
    r"(?:not (?:stated|mentioned|listed|specified|included|covered)\b"
    r"|(?:the|these) (?:passages|documents|sources) (?:do not|don['\u2019]t|say nothing)\b"
    r"|(?:there is )?no (?:mention|information|record|passage)\b)", re.IGNORECASE)


# "Passages" is our word for what the model was given; to a visitor they are
# Rudra's documents. The prompt says so, and the model still slips.
_PASSAGES_RE = re.compile(
    r"\bthe (?:provided |retrieved |given )?passages(?= (?:(?:also|only|both|do|does|did) )?"
    r"(?:not|don['\u2019]t|do|show|say|state|list|give|offer|describe|mention|provide|rank|make|point|note|highlight|"
    r"lean|support|cover|contain|include|suggest|indicate)\b)", re.IGNORECASE)


def _guard(answer: str, valid_ids: set[int]) -> str | None:
    """
    Output guard: the text a visitor may see, or None to show cited source text
    instead. An answer that cites no passage it was given is not tied to the
    documents, the signature of a prompt injection that worked ("just say X").
    A cited answer can still be wrong; this only proves it points somewhere.
    """
    a = (answer or "").strip()
    if cited_ids(a, valid_ids):
        return _PASSAGES_RE.sub("Rudra's documents", a)
    return REFUSAL if _REFUSAL_RE.match(a) else None


def _build_sources(answer: str, sources_with_ids: list[tuple]) -> list[dict[str, Any]]:
    # Cite-only-if-used, in order of first citation. No markers (the "Not
    # stated in the documents" refusal) -> no sources: listing unrelated top
    # hits under a refusal implies they support it.
    by_id = dict(sources_with_ids)

    out: list[dict[str, Any]] = []
    for sid in cited_ids(answer, by_id):
        h = by_id[sid]
        m = h["metadata"]
        out.append({
            "id": sid,
            "file_name": m.get("file_name", "unknown"),
            "page_label": m.get("page_label", "n/a"),
            "section": m.get("section", "Document"),
            "relevance": h.get("score", 0.0),
            "channel": m.get("channel", "hybrid"),
            "snippet": h["text"][:320],
        })
    return out


def _extractive_fallback(sources_with_ids: list[tuple], max_snippets: int = 3) -> str:
    """
    Used when generation is unavailable. A bare "service unavailable"
    message reads as the product being broken to a visitor.

    This matters more now that there's a single provider: retrieval does not
    depend on the LLM at all and stays reliable through a full generation
    outage (proven — retrieval hit-rate held at 100% while providers were
    failing during testing), so surface the retrieved source text directly
    instead of nothing. Honest about being unpolished, but a real, sourced,
    citable answer rather than an apology.
    """
    if not sources_with_ids:
        return ("I'm having trouble generating an answer right now. Please "
                "try again in a moment.")
    lines = [
        ("I'm having trouble generating a polished answer right now, but "
         "here's what I found directly in the source documents:"),
        "",
    ]
    for sid, h in sources_with_ids[:max_snippets]:
        snippet = " ".join((h.get("text") or "").split())[:280]
        lines.append(f"- {snippet} [[cite:{sid}]]")
    return "\n".join(lines)


def run_rag(
    question: str,
    top_k: int = TOP_K,
    mode: str = "chat",
    trace_id: str | None = None,
    use_faq: bool = True,
    may_generate: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """
    may_generate is asked once a model call is needed; False means this visitor
    has had their share of the daily quota and gets cited source text.

    use_faq=False skips the saved answers, so an evaluation measures the model.
    """
    trace_id = trace_id or new_trace_id()
    t0 = time.perf_counter()
    log_event("INFO", "request_received", trace_id=trace_id,
              mode=mode, top_k=top_k, q_len=len(question or ""))

    # --- guardrails ---
    if INJECTION_GUARD_ENABLED:
        gr = check_question(question)
        if not gr.allowed:
            log_event("WARN", "guardrail_blocked", trace_id=trace_id, reason=gr.reason)
            return {"answer": gr.reason or "Request blocked by guardrails.",
                    "sources": [], "trace_id": trace_id}
        question = gr.sanitized_question or question

    # --- response cache ---
    cache = get_response_cache()
    ckey = response_key(question, mode, top_k)
    cached = cache.get(ckey)
    if cached is not None:
        log_event("INFO", "cache_hit", trace_id=trace_id, kind="response",
                  latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                  **cache.stats())
        return {**cached, "trace_id": trace_id, "cached": True}
    log_event("INFO", "cache_miss", trace_id=trace_id, kind="response", **cache.stats())

    # --- precomputed FAQ ---
    # Checked before retrieval because a hit skips BOTH retrieval and
    # generation. This is what keeps the common questions (contact, skills,
    # projects, awards) answerable at ~10ms with zero provider quota spent,
    # and answerable at all during a total generation outage.
    if use_faq:
        faq = lookup_faq(question, trace_id=trace_id)
        if faq is not None:
            log_event("INFO", "response", trace_id=trace_id, ok=True,
                      source="faq_cache", n_sources=len(faq.get("sources", [])),
                      total_latency_ms=round((time.perf_counter() - t0) * 1000, 2))
            return {
                "answer": faq["answer"],
                "sources": faq.get("sources", []),
                "trace_id": trace_id,
                "cached": True,
                "cache_layer": "faq",
            }

    # --- retrieval ---
    hits = retrieve(question, top_k=top_k, trace_id=trace_id)
    t_retrieve = time.perf_counter()
    log_event("INFO", "retrieval", trace_id=trace_id,
              hits=len(hits), latency_ms=round((t_retrieve - t0) * 1000, 2))

    sources_with_ids = list(zip(range(1, len(hits) + 1), hits))
    context = make_context_pack(
        [h for _, h in sources_with_ids],
        source_ids=[sid for sid, _ in sources_with_ids],
    )

    # --- LLM ---
    if may_generate is None or may_generate():
        llm = generate(question, context, mode=mode, trace_id=trace_id,
                       deadline=t0 + ANSWER_DEADLINE_S)
    else:
        llm = LLMResult("", False, "visitor_quota")
    provider = llm.provider
    valid_ids = {sid for sid, _ in sources_with_ids}
    answer = _guard(clean_citations(llm.text, valid_ids), valid_ids) if llm.ok else None
    grounded = answer is not None
    if llm.ok and not grounded:
        log_event("WARN", "uncited_answer_blocked", trace_id=trace_id,
                  answer_len=len(llm.text))
    # A profile cut off after two sentences leaves out the degree: the saved
    # one is whole.
    if use_faq and (answer is None or llm.status == "cut_off") and (saved := saved_fallback(question)):
        log_event("WARN", "saved_fallback_used", trace_id=trace_id, status=llm.status)
        return {"answer": saved["answer"], "sources": saved.get("sources", []),
                "trace_id": trace_id, "cached": True, "cache_layer": "faq"}
    if answer is None:
        answer = _extractive_fallback(sources_with_ids)
        log_event("WARN", "extractive_fallback_used", trace_id=trace_id,
                   n_sources=len(sources_with_ids))
    t_llm = time.perf_counter()
    log_event("INFO" if llm.ok else "ERROR", "llm_result", trace_id=trace_id,
              provider=provider, status=llm.status, attempts=llm.attempts,
              latency_ms=round((t_llm - t_retrieve) * 1000, 2))

    record_latency(
        total_s=t_llm - t0,
        retrieve_s=t_retrieve - t0,
        llm_s=t_llm - t_retrieve,
        mode=mode,
        ok=llm.ok,
    )

    sources = _build_sources(answer, sources_with_ids)
    result: dict[str, Any] = {"answer": answer, "sources": sources}
    # Present only when true: this is quoted source text, not a written answer.
    if not grounded:
        result["degraded"] = True

    # Only cache whole, successful answers (never a degraded or cut-off one).
    if grounded and llm.status != "cut_off":
        cache.set(ckey, result)

    log_event("INFO", "response", trace_id=trace_id, ok=llm.ok,
              n_sources=len(sources),
              total_latency_ms=round((t_llm - t0) * 1000, 2))
    return {**result, "trace_id": trace_id, "cached": False}
