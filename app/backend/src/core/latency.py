# src/core/latency.py
"""
Persistent latency logging.

Every live RAG query appends one line to logs/latency.jsonl (size-capped).
The p50/p95/mean summary is computed when asked for, never on a request:

    python -m src.core.latency

Disable with RAG_LATENCY_LOG=0.
"""
from __future__ import annotations

import json
import os
import statistics
from datetime import UTC, datetime
from typing import Any

from src.core.config import LOG_DIR
from src.core.logging import append_line, previous_log

LATENCY_LOG = LOG_DIR / "latency.jsonl"

_ENABLED = os.getenv("RAG_LATENCY_LOG", "1").lower() in {"1", "true", "yes"}


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile on a non-empty list."""
    s = sorted(values)
    idx = min(int(pct * len(s)), len(s) - 1)
    return s[idx]


def record_latency(
    total_s: float,
    retrieve_s: float | None = None,
    llm_s: float | None = None,
    mode: str = "chat",
    ok: bool = True,
) -> None:
    """Append one latency record."""
    if not _ENABLED:
        return
    try:
        rec: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "total_s": round(total_s, 4),
            "retrieve_s": round(retrieve_s, 4) if retrieve_s is not None else None,
            "llm_s": round(llm_s, 4) if llm_s is not None else None,
            "mode": mode,
            "ok": ok,
        }
        append_line(LATENCY_LOG, json.dumps(rec))
    except Exception:
        # Never let latency logging break a request.
        pass


def get_summary() -> dict[str, Any]:
    """The latency summary of the kept log, or {} when it is empty."""
    totals = [r["total_s"] for r in _read_log() if r.get("total_s") is not None]
    if not totals:
        return {}
    return {
        "n": len(totals),
        "mean_s": round(statistics.mean(totals), 4),
        "p50_s": round(_percentile(totals, 0.50), 4),
        "p95_s": round(_percentile(totals, 0.95), 4),
        "min_s": round(min(totals), 4),
        "max_s": round(max(totals), 4),
    }


def _read_log() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in (previous_log(LATENCY_LOG), LATENCY_LOG):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


if __name__ == "__main__":
    print(json.dumps(get_summary(), indent=2))
