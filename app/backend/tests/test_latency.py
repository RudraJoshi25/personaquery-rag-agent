"""Latency and app logs: append on a request, summarise on read, never grow
past the cap (Cloud Run's disk is the instance's memory)."""
from __future__ import annotations

from src.core import latency, logging


def test_append_only_and_summarised_on_read(tmp_path, monkeypatch):
    log = tmp_path / "latency.jsonl"
    monkeypatch.setattr(latency, "LATENCY_LOG", log)
    monkeypatch.setattr(latency, "_read_log", lambda: 1 / 0)  # a request must not read it
    for s in (1.0, 2.0, 3.0):
        latency.record_latency(s)
    monkeypatch.undo()
    monkeypatch.setattr(latency, "LATENCY_LOG", log)
    assert [f.name for f in tmp_path.iterdir()] == ["latency.jsonl"]
    summary = latency.get_summary()
    assert (summary["n"], summary["mean_s"], summary["max_s"]) == (3, 2.0, 3.0)


def test_log_size_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(logging, "MAX_LOG_BYTES", 1000)
    path = tmp_path / "app.jsonl"
    for i in range(500):
        logging.append_line(path, f"{i:050d}")
    assert sum(f.stat().st_size for f in tmp_path.iterdir()) <= 2 * (1000 + 51)
    assert path.read_text(encoding="utf-8").splitlines()[-1].endswith("499")
