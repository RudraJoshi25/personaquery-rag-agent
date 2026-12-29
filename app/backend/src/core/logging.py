# src/core/logging.py
"""
Structured JSON logging: one JSON object per line, queryable.

Every event is written to stdout (for container log capture) and appended to
logs/app.jsonl (size-capped). Use a trace_id to correlate all events for one request.

    log_event("INFO", "retrieval", trace_id=tid, hits=8, latency_ms=37)
"""
from __future__ import annotations

import json
import os
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.core.config import LOG_DIR

APP_LOG = LOG_DIR / "app.jsonl"

_LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "WARNING": 30, "ERROR": 40}
_MIN_LEVEL = _LEVELS.get(os.getenv("LOG_LEVEL", "INFO").upper(), 20)
_TO_FILE = os.getenv("LOG_TO_FILE", "1").lower() in {"1", "true", "yes"}
_TO_STDOUT = os.getenv("LOG_TO_STDOUT", "1").lower() in {"1", "true", "yes"}

# Cloud Run's file system is the instance's own memory, so a log may not grow
# without limit. Each log keeps one previous file: at most twice this per log.
MAX_LOG_BYTES = int(os.getenv("LOG_MAX_BYTES", "1000000"))

_lock = threading.Lock()


def previous_log(path: Path) -> Path:
    return path.with_name(path.name + ".1")


def append_line(path: Path, line: str) -> None:
    """Append one line, rotating the file once it is past MAX_LOG_BYTES."""
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size >= MAX_LOG_BYTES:
            os.replace(path, previous_log(path))
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def log_event(level: str, event: str, *, trace_id: str | None = None, **fields: Any) -> dict:
    """Emit one structured log record. Returns the record (handy for tests)."""
    level = level.upper()
    rec: dict[str, Any] = {
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "level": level,
        "event": event,
    }
    if trace_id:
        rec["trace_id"] = trace_id
    rec.update(fields)

    if _LEVELS.get(level, 20) < _MIN_LEVEL:
        return rec

    line = json.dumps(rec, default=str, ensure_ascii=False)
    try:
        if _TO_STDOUT:
            stream = sys.stderr if level == "ERROR" else sys.stdout
            print(line, file=stream, flush=True)
        if _TO_FILE:
            append_line(APP_LOG, line)
    except Exception:
        pass  # logging must never break the request
    return rec


def new_trace_id() -> str:
    import uuid
    return uuid.uuid4().hex[:12]
