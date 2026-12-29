"""FAQ build script: answers resolve against the real index."""
from __future__ import annotations

import re

from scripts import precompute_faq as pf
from src.eval.metrics import opens_with_job_search


class _FakeEmbedder:
    def embed_query(self, q):
        return [1.0, 0.0]


def test_overrides_resolve_and_cite_every_source():
    for q, o in pf.FAQ_OVERRIDES.items():
        sources = pf._resolve_sources(o["sources"])
        cited = {int(n) for m in re.findall(r"\[\[cite:([\d,\s]+)\]\]", o["answer"])
                 for n in m.split(",")}
        assert cited == {s["id"] for s in sources}, q


def test_no_answer_opens_with_the_job_search_unasked():
    for q, o in pf.FAQ_OVERRIDES.items():
        assert not opens_with_job_search(q, o["answer"]), q


def test_every_golden_question_has_a_written_answer():
    assert set(pf._load_eval_questions()) <= set(pf.FAQ_OVERRIDES)


def test_aliases_copy_their_target(monkeypatch):
    monkeypatch.setattr(pf, "get_embedder", lambda: _FakeEmbedder())
    by_q = {e["question"]: e for e in pf.build()}
    for alias, target in pf.FAQ_ALIASES.items():
        assert by_q[alias]["answer"] == by_q[target]["answer"], alias
