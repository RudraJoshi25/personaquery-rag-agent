# src/eval/retrieval_report.py
"""
Retrieval-only report over the visitor set. No LLM call, so it is free to run
as often as you like.

For every question: which evidence groups the top k covered, where the first
relevant passage ranked, what came back, and what a visitor would hit before
retrieval runs at all (the guardrail, then the FAQ cache).

    python -m src.eval.retrieval_report --split dev --json before.json
    python -m src.eval.retrieval_report --split dev --min-coverage 0.8

Exits 0 unless --min-coverage or --min-hit is given and missed. Query
expansion is off unless --expand: it calls the LLM and makes runs vary.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.eval.metrics import (
    evidence_coverage,
    first_relevant_rank,
    full_coverage,
    groups_satisfied,
    noise_share,
    reciprocal_rank,
)
from src.eval.visitor_set import (
    SET_PATH,
    chunk_label,
    group_label,
    load_chunks,
    load_set,
    resolves,
    source_to_chunk,
)

Retriever = Callable[[str, int], list[dict[str, Any]]]


def _mean(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(known) / len(known), 4) if known else None


def faq_probe(question: str) -> dict[str, Any]:
    """
    What the FAQ cache does with this question. lookup_faq decides hit or
    miss; the nearest entry is read separately because lookup_faq says nothing
    about a miss, and how near a miss was is the interesting part.
    """
    import numpy as np

    from src.rag import faq_cache
    from src.rag.embedder import get_embedder

    hit = faq_cache.lookup_faq(question)
    if hit:
        return {"hit": True, "matched": hit["faq_matched"], "similarity": hit["faq_similarity"],
                "sources": hit.get("sources", [])}
    data = faq_cache._load()
    if not data:
        return {"hit": False, "matched": None, "similarity": None, "sources": [], "cache": "disabled or stale"}
    q = np.array(get_embedder().embed_query(question), dtype="float32")
    sims = data["_matrix"] @ (q / (np.linalg.norm(q) + 1e-12))
    best = int(np.argmax(sims))
    return {"hit": False, "matched": data["entries"][best]["question"],
            "similarity": round(float(sims[best]), 4), "sources": []}


def evaluate(
    rows: list[dict[str, Any]],
    retrieve: Retriever,
    k: int,
    chunks: list[dict[str, Any]],
    faq: Callable[[str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    from src.rag.guardrails import check_question

    items = []
    for row in rows:
        ev, q = row["evidence"], row["question"]
        item: dict[str, Any] = {key: row.get(key) for key in
                                ("id", "category", "split", "question", "answerable", "requires_corpus")}
        # A failed question scores as a miss: leaving it out would flatter the run.
        try:
            hits = retrieve(q, k)
        except Exception as exc:
            hits, item["error"] = [], f"{type(exc).__name__}: {exc}"
        found = groups_satisfied(ev, hits, k)
        item.update(
            coverage=evidence_coverage(ev, hits, k),
            full=full_coverage(ev, hits, k),
            first_rank=first_relevant_rank(ev, hits, k),
            rr=reciprocal_rank(ev, hits, k),
            noise=noise_share(ev, hits, k),
            missing=[group_label(g) for g, ok in zip(ev, found) if not ok],
            n_returned=len(hits),
            retrieved=[chunk_label(h) for h in hits[:k]],
            guard_blocked=not check_question(q).allowed,
            # retrieve() falls back silently when a model fails to load, and
            # the numbers then describe a different system.
            reranked=all("colbert_score" in h for h in hits) if hits else None,
            dense=any((h.get("metadata") or {}).get("vec_sim") for h in hits) if hits else None,
        )
        if faq:
            try:
                f = faq(q)
                srcs = [source_to_chunk(s, chunks) for s in f.pop("sources")]
                item["faq"] = {**f, "coverage": evidence_coverage(ev, srcs) if f["hit"] else None}
            except Exception as exc:
                item["faq"] = {"hit": None, "matched": None, "similarity": None,
                               "error": f"{type(exc).__name__}: {exc}"}
        items.append(item)
    return items


def summarise(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Averages over answerable questions; the rest only have an FAQ/guard column."""
    scored = [i for i in items if i["coverage"] is not None]
    return {
        "n": len(items),
        "n_scored": len(scored),
        "coverage": _mean([i["coverage"] for i in scored]),
        "full": _mean([float(i["full"]) for i in scored]),
        "hit": _mean([float(i["coverage"] > 0) for i in scored]),
        "mrr": _mean([i["rr"] for i in scored]),
        "noise": _mean([i["noise"] for i in scored]),
        "faq_hits": sum(bool((i.get("faq") or {}).get("hit")) for i in items),
        "guard_blocked": sum(i["guard_blocked"] for i in items),
    }


def breakdown(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Questions whose evidence is not in the corpus yet stay out of every average."""
    main = [i for i in items if not i["requires_corpus"]]
    pending = [i for i in items if i["requires_corpus"]]
    out = {"all": summarise(main)}
    for split in ("dev", "held"):
        if sub := [i for i in main if i["split"] == split]:
            out[f"split:{split}"] = summarise(sub)
    for cat in dict.fromkeys(i["category"] for i in main):
        out[cat] = summarise([i for i in main if i["category"] == cat])
    for tag in dict.fromkeys(i["requires_corpus"] for i in pending):
        out[f"needs corpus:{tag}"] = summarise([i for i in pending if i["requires_corpus"] == tag])
    return out


def _fmt(v: float | None, pct: bool = True) -> str:
    if v is None:
        return "-"
    return f"{v * 100:.0f}%" if pct else f"{v:.2f}"


def print_items(items: list[dict[str, Any]]) -> None:
    for i in items:
        rank = i["first_rank"] or "-"
        print(f"{i['id']:5} {i['split']:4} cov={_fmt(i['coverage']):>4} rank={rank!s:>2} | {i['question'][:70]}")
        if i.get("error"):
            print(f"      ERROR {i['error']}")
        if i["missing"]:
            print(f"      missing: {'; '.join(i['missing'])}")
        print(f"      got {i['n_returned']}: {', '.join(i['retrieved'])}")
        f = i.get("faq")
        if f:
            state = {True: "HIT", False: "miss", None: "error"}[f["hit"]]
            tail = f" cov={_fmt(f.get('coverage'))}" if f["hit"] else ""
            sim = f" {f['similarity']:.3f}" if f["similarity"] is not None else ""
            print(f"      faq {state}{sim}{tail} {f['matched'] or f.get('error') or f.get('cache') or ''}")
        if i["guard_blocked"]:
            print("      GUARDRAIL BLOCKS THIS QUESTION")


def print_table(summary: dict[str, Any], k: int) -> None:
    print(f"\n{'':26}{'n':>4}{'scored':>8}{'cover@' + str(k):>10}{'full':>7}{'hit':>7}{'MRR':>7}"
          f"{'noise':>7}{'faq':>5}{'guard':>7}")
    for name, s in summary.items():
        print(f"{name:26}{s['n']:>4}{s['n_scored']:>8}{_fmt(s['coverage']):>10}{_fmt(s['full']):>7}"
              f"{_fmt(s['hit']):>7}{_fmt(s['mrr'], False):>7}{_fmt(s['noise']):>7}"
              f"{s['faq_hits']:>5}{s['guard_blocked']:>7}")


def print_warnings(items: list[dict[str, Any]], rows: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> None:
    n_err = sum("error" in i for i in items)
    if n_err:
        print(f"!! {n_err} question(s) raised an error and were scored as misses.")
    if n := sum(i["reranked"] is False for i in items):
        print(f"!! ColBERT did not score {n} question(s): these are fusion-order results.")
    # One question can fairly be all keyword hits; every question cannot.
    if items and not any(i["dense"] for i in items):
        print("!! No vector scores on any question: these are keyword-only results.")
    if n := sum("error" in (i.get("faq") or {}) for i in items):
        print(f"!! The FAQ cache could not be checked for {n} question(s).")
    for r in rows:
        dead = [ref for g in r["evidence"] for ref in g if not resolves(ref, chunks)]
        if dead and not r.get("requires_corpus"):
            print(f"!! {r['id']}: {len(dead)} evidence ref(s) match no passage; fix visitor_qa.jsonl.")
        if r.get("requires_corpus") and not dead:
            print(f"!! {r['id']}: evidence is in the index now; drop its requires_corpus tag.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default=str(SET_PATH), help="question file (default: visitor_qa.jsonl)")
    ap.add_argument("--split", choices=["dev", "held", "all"], default="all")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--json", help="write full results to this path")
    ap.add_argument("--expand", action="store_true", help="allow query expansion (LLM calls)")
    ap.add_argument("--no-faq", action="store_true", help="skip the FAQ cache check")
    ap.add_argument("--quiet", action="store_true", help="print the table only")
    ap.add_argument("--min-coverage", type=float, help="exit 1 below this mean coverage (0-1)")
    ap.add_argument("--min-hit", type=float, help="exit 1 below this hit rate (0-1)")
    a = ap.parse_args(argv)

    # Before the pipeline is imported: both settings are read at import time.
    os.environ.setdefault("LOG_TO_STDOUT", "0")
    if not a.expand:
        os.environ["QUERY_EXPANSION_ENABLED"] = "false"

    from src.rag.faq_cache import index_sha
    from src.rag.retrieve_custom import retrieve

    rows, chunks = load_set(a.set, a.split), load_chunks()
    items = evaluate(rows, lambda q, k: retrieve(q, top_k=k), a.k, chunks, None if a.no_faq else faq_probe)
    summary = breakdown(items)

    if not a.quiet:
        print_items(items)
    print_table(summary, a.k)
    print_warnings(items, rows, chunks)

    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"timestamp": datetime.now(UTC).isoformat(timespec="seconds"), "set": Path(a.set).name,
                "split": a.split, "k": a.k, "expansion": a.expand, "index_sha": index_sha(),
                "n_passages": len(chunks)}
        out.write_text(json.dumps({"meta": meta, "summary": summary, "items": items},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nSaved -> {out}")

    failed = False
    for name, floor in (("coverage", a.min_coverage), ("hit", a.min_hit)):
        got = summary["all"][name] or 0.0
        if floor is not None and got < floor:
            print(f"BELOW FLOOR: {name} {got:.3f} < {floor}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
