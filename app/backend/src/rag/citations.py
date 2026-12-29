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

# NFKC does not fold the lenticular brackets, so they are listed. A bare "[1]"
# is left alone, as it could be ordinary text; "[[4]]" could not.
MARKER_RE = re.compile(r"[\[\u3010\uff3b]{1,2}\s*cite\s*[:\uff1a]([^\[\]\u3010\u3011\uff3b\uff3d]*)[\]\u3011\uff3d]{1,2}",
                       re.IGNORECASE)
_BARE_RE = re.compile(r"\[\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]\]")
# "[[cite:2 | p.1 | SUMMARY]]": the page of a copied passage header, not an id.
_PAGE_RE = re.compile(r"\bp\.\s*\d+", re.IGNORECASE)
_IDS_RE = re.compile(r"(\d+)(?:\s*[-\u2010-\u2015]\s*(\d+))?")


def _ids(body: str, valid: Collection[int]) -> list[int]:
    out: list[int] = []
    for first, last in _IDS_RE.findall(_PAGE_RE.sub("", body)):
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

    text = _BARE_RE.sub(r"[[cite:\1]]", answer or "")
    # The lookbehind keeps a long run of spaces from being tried at every start.
    return re.sub(rf"(?<![ \t])([ \t]*){MARKER_RE.pattern}", fix, text, flags=re.IGNORECASE).strip()
