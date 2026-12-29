# src/eval/visitor_set.py
"""
Loading for visitor_qa.jsonl, shared by retrieval_report, answer_eval and the
tests. Stdlib only, so the set can be checked without the models installed.

One JSON object per line:
  id, category, split    "dev" to tune on, "held" to look at only at the end
  question, answerable   answerable=false means the documents don't say
  evidence               groups of refs; any one ref in a group satisfies it
  must_include           facts the answer needs; a nested list means any one of
  must_not_include       text only a wrong answer would contain
  family                 (optional) same question reworded; never spans splits
  core                   (optional) in the default answer_eval subset; dev only
  decline_ok             (optional) opening with "not stated" is fair here, e.g. on
                         a false premise or a judgement the documents don't make
  requires_corpus        (optional) evidence that is not in the index yet
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.eval.metrics import _norm, ref_matches

SET_PATH = Path(__file__).resolve().parent / "visitor_qa.jsonl"
CHUNKS_PATH = Path(__file__).resolve().parents[2] / "storage" / "chunks.jsonl"

_SHORT = {
    "Rudra_CV.pdf": "cv", "linkedin-profile.md": "li", "projects.md": "proj",
    "education.md": "edu", "awards-and-certifications.md": "award",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(s) for s in lines if s.strip() and not s.startswith("#")]


def load_set(path: Path | str = SET_PATH, split: str = "all") -> list[dict[str, Any]]:
    rows = _read_jsonl(Path(path))
    return rows if split == "all" else [r for r in rows if r["split"] == split]


def load_chunks(path: Path | str = CHUNKS_PATH) -> list[dict[str, Any]]:
    return _read_jsonl(Path(path))


def chunk_label(p: Mapping[str, Any]) -> str:
    """Compact name for a passage, e.g. "cv:SUMMARY" or "proj:PersonaQuery#1"."""
    m = p.get("metadata") or p
    name = str(m.get("file_name") or "?")
    section = str(m.get("section") or "?").split(" — ")[0][:24].strip()
    part = int(m.get("chunk_id") or 0)
    return f"{_SHORT.get(name, name)}:{section}" + (f"#{part}" if part else "")


def ref_label(ref: Mapping[str, Any]) -> str:
    base = chunk_label({"file_name": ref["file"], "section": ref.get("section")})
    return f"{base}~{ref['contains'][:20]}" if ref.get("contains") else base


def group_label(group: Sequence[Mapping[str, Any]]) -> str:
    """A missing group, named by its first ref: that one is the best passage."""
    more = f" (+{len(group) - 1})" if len(group) > 1 else ""
    return ref_label(group[0]) + more


def resolves(ref: Mapping[str, Any], chunks: Sequence[Mapping[str, Any]]) -> bool:
    return any(ref_matches(ref, c) for c in chunks)


def source_to_chunk(source: Mapping[str, Any], chunks: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """
    The full passage behind an API source. Sources carry only the first few
    hundred characters, so a ref's `contains` could miss text that was cited.
    Falls back to the source itself if the index has changed underneath it.
    """
    snippet = _norm(source.get("snippet", ""))
    for c in chunks:
        m = c["metadata"]
        if (m.get("file_name") == source.get("file_name")
                and m.get("section") == source.get("section")
                and snippet and _norm(c["text"]).startswith(snippet)):
            return c
    return source
