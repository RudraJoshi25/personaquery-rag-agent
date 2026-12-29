# src/rag/citations.py
"""
Citation markers in a generated answer: one canonical form, real ids only.

The contract with the site is [[cite:1,3]]. Models drift from it ([cite:1],
full-width brackets, "1, 3", "1-3") and sometimes cite a passage that was
never in the context. An unparsed marker shows up as text on the page and an
invented id makes an unsupported claim look sourced, so both are settled here,
before anything decides whether the answer is grounded.
"""
from __future__ import annotations

import re
from collections.abc import Collection

# NFKC does not fold the lenticular brackets, so they are listed. A colon-less
# or bare "[1]" is left alone: it could be ordinary text.
MARKER_RE = re.compile(r"[\[\u3010\uff3b]{1,2}\s*cite\s*[:\uff1a]([^\[\]\u3010\u3011\uff3b\uff3d]*)[\]\u3011\uff3d]{1,2}",
                       re.IGNORECASE)
_IDS_RE = re.compile(r"(\d+)(?:\s*[-\u2010-\u2015]\s*(\d+))?")


def _ids(body: str, valid: Collection[int]) -> list[int]:
    out: list[int] = []
    for first, last in _IDS_RE.findall(body):
        lo, hi = int(first), int(last or first)
        out += [i for i in sorted(valid) if lo <= i <= hi and i not in out]
    return out


def cited_ids(answer: str, valid: Collection[int]) -> list[int]:
    """Valid passage ids in order of first citation."""
    out: list[int] = []
    for m in MARKER_RE.finditer(answer or ""):
        out += [i for i in _ids(m.group(1), valid) if i not in out]
    return out


def clean_citations(answer: str, valid: Collection[int]) -> str:
    """Rewrite every marker as [[cite:1,3]] and drop ids that match no passage
    (and the marker with them, when none is left)."""
    def fix(m: re.Match[str]) -> str:
        ids = _ids(m.group(2), valid)
        return f"{m.group(1)}[[cite:{','.join(map(str, ids))}]]" if ids else ""

    return re.sub(rf"([ \t]*){MARKER_RE.pattern}", fix, answer or "", flags=re.IGNORECASE).strip()
