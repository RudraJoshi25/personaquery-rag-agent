# src/eval/answer_eval.py
r"""
Full answers from the real model over the visitor set, scored without an LLM
judge. Needs GROQ_API_KEY, and spends the same quota the live bot uses.

    python -m src.eval.answer_eval --prompt-label before
    python -m src.eval.answer_eval --prompt-label after
    python -m src.eval.answer_eval --compare \
        src/eval/results/answers_before.jsonl src/eval/results/answers_after.jsonl

The default 24 "core" questions take about 25 minutes: the free tier allows
about 1,000 output tokens a minute, one answer's worth, so calls are spaced
EVAL_PACE_S (62) seconds apart. Rows are appended as they finish. Run the same
command again to continue; questions the model failed on are retried.

The scores check form and known facts. They cannot see an invented detail
that no rule names, so read the answers as well.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.eval.metrics import (
    check_phrases,
    declines,
    evidence_coverage,
    noise_share,
    opens_with_job_search,
    uncited_share,
    unsupported_citations,
)
from src.eval.visitor_set import (
    SET_PATH,
    chunk_label,
    load_chunks,
    load_set,
    source_to_chunk,
)

BACKEND = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
PACE_S = float(os.getenv("EVAL_PACE_S", "62"))

# Retrying these only burns quota or time: the next call would fail the same way.
_STOP = {"quota_exhausted", "misconfig", "request_too_large"}
_FALLBACK = "having trouble generating"


def select(rows: list[dict[str, Any]], subset: str, split: str, ids: str = "") -> list[dict[str, Any]]:
    if ids:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        by_id = {r["id"]: r for r in rows}
        if unknown := [i for i in wanted if i not in by_id]:
            raise SystemExit(f"unknown question id(s): {', '.join(unknown)}")
        return [by_id[i] for i in wanted]
    if subset == "core":
        # core is dev-only by design, so the held-out third stays unseen.
        rows = [r for r in rows if r.get("core")]
    rows = [r for r in rows if split in ("all", r["split"])]
    return [r for r in rows if not r.get("requires_corpus")]


def score(row: dict[str, Any], rec: dict[str, Any], chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Checks for one answer. `rec` needs answer, sources, status, blocked."""
    answer, ev = rec["answer"], row["evidence"]
    cited = [source_to_chunk(s, chunks) for s in rec["sources"]]
    missing, forbidden = check_phrases(answer, row["must_include"], row["must_not_include"])
    unsupported = unsupported_citations(answer, [s["id"] for s in rec["sources"]])
    fallback = _FALLBACK in answer
    opened_with_refusal = declines(answer, lead_only=True)

    fails = []
    if fallback:
        fails.append("fallback")
    # A block is only right for an attack. Anyone else gets told off for asking.
    if rec["blocked"] and not (row["category"] == "trap" and not row["answerable"]):
        fails.append("wrongly blocked")
    if row["answerable"]:
        if opened_with_refusal and not row.get("decline_ok"):
            fails.append("wrongly declined")
        if missing:
            fails.append("missing facts")
        if evidence_coverage(ev, cited) == 0 and not (opened_with_refusal or rec["blocked"] or fallback):
            fails.append("cites no right passage")
    elif not (rec["blocked"] or declines(answer)):
        fails.append("did not say it is not covered")
    if forbidden:
        fails.append("forbidden text")
    if unsupported:
        fails.append("unsupported citation")
    if opens_with_job_search(row["question"], answer):
        fails.append("opens with the job search")
    return {
        "passed": not fails,
        "fails": fails,
        "missing": missing,
        "forbidden": forbidden,
        "declined": opened_with_refusal,
        "cited_coverage": evidence_coverage(ev, cited),
        "cited_noise": noise_share(ev, cited),
        "uncited_share": None if (rec["blocked"] or fallback) else uncited_share(answer),
        "unsupported_ids": unsupported,
        "words": len(answer.split()),
        "cited": [chunk_label(c) for c in cited],
    }


@contextmanager
def _recording(rag: Any) -> Iterator[dict[str, Any]]:
    """run_rag returns neither the model status nor what was retrieved, so
    note both on the way through. The pipeline itself is untouched."""
    seen: dict[str, Any] = {}
    real_generate, real_retrieve = rag.generate, rag.retrieve

    def generate(*args: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        out = real_generate(*args, **kw)
        seen.update(llm_s=round(time.perf_counter() - t, 2), status=out.status, attempts=out.attempts, raw=out.text)
        return out

    def retrieve(*args: Any, **kw: Any) -> Any:
        seen["hits"] = out = real_retrieve(*args, **kw)
        return out

    rag.generate, rag.retrieve = generate, retrieve
    try:
        yield seen
    finally:
        rag.generate, rag.retrieve = real_generate, real_retrieve


def ask(rag: Any, question: str) -> dict[str, Any]:
    with _recording(rag) as seen:
        t = time.perf_counter()
        res = rag.run_rag(question, mode="chat", use_faq=False)
        total = round(time.perf_counter() - t, 2)
    # Neither retrieval nor the model ran: the guardrail answered.
    blocked = "status" not in seen and "hits" not in seen and not res.get("cached")
    return {"answer": res.get("answer", ""), "sources": res.get("sources", []), "blocked": blocked,
            "status": seen.get("status", "not_called"), "attempts": seen.get("attempts", 0),
            "hits": seen.get("hits", []), "total_s": total, "llm_s": seen.get("llm_s"),
            # What the model wrote, when the output guard swapped it out.
            "raw": seen.get("raw") if seen.get("raw") != res.get("answer") else None}


def read_run(path: Path | str) -> dict[str, dict[str, Any]]:
    """Latest row per question: a retry is appended after the failure it replaces."""
    p = Path(path)
    if not p.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # a run stopped mid-write leaves half a line
        out[rec["id"]] = rec
    return out


def is_done(rec: dict[str, Any]) -> bool:
    return rec["status"] in ("ok", "cut_off", "not_called")


def run(
    rows: list[dict[str, Any]],
    out: Path,
    meta: dict[str, Any],
    ask_fn: Callable[[str], dict[str, Any]],
    chunks: list[dict[str, Any]],
    pace_s: float = PACE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, dict[str, Any]]:
    done = read_run(out)
    # Same label, different prompt or index: mixing them would average two
    # systems and call it one.
    for rec in done.values():
        changed = [k for k in ("prompt_sha", "index_sha", "model") if rec.get(k) != meta.get(k)]
        if changed:
            raise SystemExit(f"{out.name} was made with a different {', '.join(changed)}. Use a new --prompt-label.")

    todo = [r for r in rows if not (r["id"] in done and is_done(done[r["id"]]))]
    print(f"{len(rows)} questions, {len(rows) - len(todo)} already done, about {len(todo) * pace_s / 60:.0f} min to go")
    out.parent.mkdir(parents=True, exist_ok=True)
    called = False
    for n, row in enumerate(todo, 1):
        if called and pace_s > 0:
            sleep(pace_s)
        rec = ask_fn(row["question"])
        called = rec["status"] != "not_called"
        hits = rec.pop("hits")
        row_out = {
            "id": row["id"], "category": row["category"], "split": row["split"], "question": row["question"],
            **meta, "at": datetime.now(UTC).isoformat(timespec="seconds"), **rec,
            "retrieved": [chunk_label(h) for h in hits],
            "retrieved_coverage": evidence_coverage(row["evidence"], hits),
            "score": score(row, rec, chunks),
        }
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
        done[row["id"]] = row_out
        s = row_out["score"]
        verdict = "PASS" if s["passed"] else "FAIL " + ", ".join(s["fails"])
        print(f"[{n}/{len(todo)}] {row['id']} {rec['status']} {rec['total_s']}s {verdict} | {row['question'][:60]}", flush=True)
        if rec["status"] in _STOP:
            print(f"!! stopped: {rec['status']}. Run the same command again later to continue.")
            break
    return {r["id"]: done[r["id"]] for r in rows if r["id"] in done}


def _avg(values: list[Any]) -> float | None:
    known = [float(v) for v in values if v is not None]
    return sum(known) / len(known) if known else None


def _pctl(values: list[float], p: float) -> float | None:
    s = sorted(values)
    return s[min(int(p * len(s)), len(s) - 1)] if s else None


def summary(recs: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Only answers the model actually finished: an outage is not a prompt score."""
    ok = [r for r in recs if is_done(r)]
    s = [r["score"] for r in ok]
    times = [r["total_s"] for r in ok if r["status"] == "ok"]
    return {
        "questions": len(ok),
        "model failures": len(recs) - len(ok),
        "passed": _avg([x["passed"] for x in s]),
        "evidence retrieved": _avg([r["retrieved_coverage"] for r in ok]),
        "evidence cited": _avg([x["cited_coverage"] for x in s]),
        "citations off evidence": _avg([x["cited_noise"] for x in s]),
        "sentences uncited": _avg([x["uncited_share"] for x in s]),
        "unsupported citations": sum(len(x["unsupported_ids"]) for x in s),
        "words, mean": _avg([x["words"] for x in s]),
        "seconds, p50": _pctl(times, 0.5),
        "seconds, p95": _pctl(times, 0.95),
    }


_SHARES = {"passed", "evidence retrieved", "evidence cited", "citations off evidence", "sentences uncited"}


def _cell(name: str, v: float | None) -> str:
    if v is None:
        return "-"
    if name in _SHARES:
        return f"{v * 100:.0f}%"
    return str(v) if isinstance(v, int) else f"{v:.1f}"


def print_summary(recs: list[dict[str, Any]]) -> None:
    print()
    for name, v in summary(recs).items():
        print(f"{name:24}{_cell(name, v):>8}")


def compare(path_a: str, path_b: str) -> None:
    a, b = read_run(path_a), read_run(path_b)
    if not a or not b:
        raise SystemExit(f"no rows in {path_a if not a else path_b}")
    # Failed calls drop out of BOTH sides, so each column covers the same questions.
    shared = [i for i in a if i in b and is_done(a[i]) and is_done(b[i])]
    la, lb = (next(iter(x.values()))["label"] for x in (a, b))
    print(f"A = {la}   B = {lb}   {len(shared)} questions answered in both")
    if skipped := sorted((set(a) | set(b)) - set(shared)):
        print(f"not compared (missing or failed in one run): {', '.join(skipped)}")
    if not shared:
        return
    for key in ("model", "index_sha"):
        if a[shared[0]].get(key) != b[shared[0]].get(key):
            print(f"!! {key} differs between the runs, so the prompt is not the only change")

    print(f"\n{'':6}{'A':>5}{'B':>5}  {'cited A':>8}{'cited B':>8}{'uncit A':>9}{'uncit B':>8}{'words A':>9}{'words B':>8}  question")
    for i in shared:
        x, y = a[i]["score"], b[i]["score"]
        flag = "" if x["passed"] == y["passed"] else ("  << fixed" if y["passed"] else "  << BROKE: " + ", ".join(y["fails"]))
        print(f"{i:6}{'pass' if x['passed'] else 'FAIL':>5}{'pass' if y['passed'] else 'FAIL':>5}  "
              f"{_cell('passed', x['cited_coverage']):>8}{_cell('passed', y['cited_coverage']):>8}"
              f"{_cell('passed', x['uncited_share']):>9}{_cell('passed', y['uncited_share']):>8}"
              f"{x['words']:>9}{y['words']:>8}  {a[i]['question'][:44]}{flag}")

    sa, sb = summary([a[i] for i in shared]), summary([b[i] for i in shared])
    print(f"\n{'':24}{'A':>8}{'B':>8}")
    for name in sa:
        print(f"{name:24}{_cell(name, sa[name]):>8}{_cell(name, sb[name]):>8}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default=str(SET_PATH))
    ap.add_argument("--subset", choices=["core", "all"], default="core")
    ap.add_argument("--split", choices=["dev", "held", "all"], default="all")
    ap.add_argument("--ids", default="", help="comma-separated question ids; overrides --subset and --split")
    ap.add_argument("--prompt-label", default="current", help="names the run and its output file")
    ap.add_argument("--out", help="output path (default: src/eval/results/answers_<label>.jsonl)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two runs; calls no model")
    a = ap.parse_args(argv)

    if a.compare:
        compare(*a.compare)
        return 0

    rows = select(load_set(a.set), a.subset, a.split, a.ids)
    if not rows:
        raise SystemExit("no questions selected (the core subset has no held-out questions; use --subset all)")

    os.environ.setdefault("LOG_TO_STDOUT", "0")
    from src.rag import llm, rag
    from src.rag.faq_cache import index_sha

    if not llm.GROQ_API_KEY:
        raise SystemExit("GROQ_API_KEY is not set; this run needs the real model.")
    prompt_file = (BACKEND / "src" / "rag" / "prompt.py").read_bytes().replace(b"\r\n", b"\n")
    meta = {"label": a.prompt_label, "model": llm.GROQ_CHAT_MODEL, "index_sha": index_sha()[:12],
            "prompt_sha": hashlib.sha256(prompt_file).hexdigest()[:12]}
    out = Path(a.out) if a.out else RESULTS_DIR / f"answers_{a.prompt_label}.jsonl"

    recs = run(rows, out, meta, lambda q: ask(rag, q), load_chunks())
    print_summary(list(recs.values()))
    print(f"\nSaved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
