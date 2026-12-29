"""Citation markers: near misses are normalised, invented ids never survive."""
from __future__ import annotations

import pytest

from src.rag.citations import cited_ids, clean_citations

VALID = {1, 2, 3}


@pytest.mark.parametrize("raw,clean", [
    ("A [[cite:1]].", "A [[cite:1]]."),
    ("A [cite:1].", "A [[cite:1]]."),
    ("A [[cite: 1, 3]].", "A [[cite:1,3]]."),
    ("A [[Cite:1,1]].", "A [[cite:1]]."),
    ("A \u3010cite:1\u3011.", "A [[cite:1]]."),
    ("A \u3010\u3010cite:1,3\u3011\u3011.", "A [[cite:1,3]]."),
    ("A \uff3bcite\uff1a2\uff3d.", "A [[cite:2]]."),
    ("A [[cite:1-3]].", "A [[cite:1,2,3]]."),
    ("A [[cite:SOURCE 2]].", "A [[cite:2]]."),
    ("A [[cite:99]].", "A."),
    ("A [[cite:0]] b [[cite:2,99]].", "A b [[cite:2]]."),
    ("A [[cite:1-99999999999]].", "A [[cite:1,2,3]]."),
    ("A list[0] and [1] stay.", "A list[0] and [1] stay."),
    ("", ""),
])
def test_clean(raw, clean):
    assert clean_citations(raw, VALID) == clean
    assert clean_citations(clean, VALID) == clean


def test_ids_come_in_order_of_first_citation():
    assert cited_ids("a [[cite:3]] b [[cite:1,3]] c [[cite:2]]", VALID) == [3, 1, 2]
