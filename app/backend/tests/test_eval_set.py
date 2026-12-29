"""visitor_qa.jsonl must stay true to the index, and its two runners must
score honestly. No models needed: retrieval and generation are stand-ins."""
from __future__ import annotations

import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest

from src.eval import answer_eval, retrieval_report
from src.eval.metrics import check_phrases, ref_matches
from src.eval.visitor_set import load_chunks, load_set, resolves, source_to_chunk

ROWS = load_set()
CHUNKS = load_chunks()
CATEGORIES = {
    "identity_overview", "contact_logistics", "projects", "experience", "education",
    "awards_research_patent", "skills", "multi_part", "casual_typo", "pronoun_only",
    "unanswerable", "trap", "fair_but_suspicious",
}
# Two sets of 40 by writers who had seen neither the documents nor the code. The
# first exposed a weakness and was used to choose its fix, so it is dev now.
UNSEEN = {"unseen_1", "unseen_2"}


# --- the set ------------------------------------------------------------------

def test_every_evidence_ref_resolves():
    """A re-ingest that renames a section or drops a phrase shows up here,
    not as a mysterious fall in retrieval scores."""
    dead = [(r["id"], ref) for r in ROWS if not r.get("requires_corpus")
            for group in r["evidence"] for ref in group if not resolves(ref, CHUNKS)]
    assert not dead, dead


def test_required_facts_are_in_the_labelled_evidence():
    """must_include is only fair if the evidence says it. Skipped where the
    right answer is a correction, which no passage spells out."""
    bad = []
    for r in ROWS:
        if r.get("requires_corpus") or r.get("decline_ok"):
            continue
        refs = [ref for group in r["evidence"] for ref in group]
        text = "\n".join(c["metadata"]["section"] + " " + c["text"] for c in CHUNKS
                         if any(ref_matches(ref, c) for ref in refs))
        if missing := check_phrases(text, r["must_include"])[0]:
            bad.append((r["id"], missing))
    assert not bad, bad


def test_rows_are_well_formed():
    assert len(ROWS) == 190
    assert len({r["id"] for r in ROWS}) == len(ROWS)
    assert {r["category"] for r in ROWS} == CATEGORIES | UNSEEN
    for r in ROWS:
        assert r["split"] in {"dev", "held"}, r["id"]
        assert 0 < len(r["question"]) <= 300, r["id"]          # the API's limit
        assert bool(r["evidence"]) is r["answerable"], r["id"]
        assert all(r["evidence"]), r["id"]                     # no empty group


def test_splits_are_stratified_and_do_not_leak():
    share = sum(r["split"] == "held" for r in ROWS) / len(ROWS)
    assert 0.28 <= share <= 0.45
    for cat in CATEGORIES:
        assert {r["split"] for r in ROWS if r["category"] == cat} == {"dev", "held"}, cat
    families: dict[str, set[str]] = {}
    for r in ROWS:
        if r.get("family"):
            families.setdefault(r["family"], set()).add(r["split"])
    assert not {f for f, s in families.items() if len(s) > 1}
    dupes = [q for q, n in Counter(re.sub(r"\W+", " ", r["question"].lower()).strip() for r in ROWS).items() if n > 1]
    assert not dupes


def test_core_subset_is_dev_only_and_broad():
    core = [r for r in ROWS if r.get("core")]
    assert len(core) == 24
    assert {r["split"] for r in core} == {"dev"}
    assert {r["category"] for r in core} == CATEGORIES
    assert not any(r.get("requires_corpus") for r in core)


def test_no_private_contact_details():
    blob = json.dumps(ROWS)
    assert set(re.findall(r"[\w.]+@[\w.]+\w", blob)) <= {"rudrajoshi.cs@gmail.com"}
    assert not re.search(r"\+?61[\s-]?4\d{2}|\b04\d{2}[\s-]?\d{3}", blob)


def test_source_to_chunk_recovers_text_past_the_snippet():
    c = max(CHUNKS, key=lambda c: len(c["text"]))
    src = {"id": 1, "file_name": c["metadata"]["file_name"], "section": c["metadata"]["section"],
           "snippet": c["text"][:320]}
    assert len(c["text"]) > 320
    assert source_to_chunk(src, CHUNKS) is c
    gone = {**src, "snippet": "text that is no longer in the index"}
    assert source_to_chunk(gone, CHUNKS) is gone


# --- retrieval_report -----------------------------------------------------------

def _row(**kw):
    return {"id": "x1", "category": "skills", "split": "dev", "question": "q", "answerable": True,
            "evidence": [[{"file": "a.md", "section": "One"}], [{"file": "a.md", "section": "Two"}]],
            "must_include": [], "must_not_include": [], **kw}


def _hit(section, **meta):
    return {"text": section, "colbert_score": 1.0,
            "metadata": {"file_name": "a.md", "section": section, "vec_sim": 0.5, **meta}}


def test_report_scores_everything_the_model_would_read():
    many = [_hit("x")] * 3 + [_hit("One")]
    item, = retrieval_report.evaluate([_row()], lambda q, k: many, 3, CHUNKS)
    assert item["coverage"] == 0.5 and item["n_returned"] == len(item["retrieved"]) == 4
    item, = retrieval_report.evaluate([_row()], lambda q, k: [_hit("One")], 8, CHUNKS)
    assert (item["coverage"], item["first_rank"], item["noise"]) == (0.5, 1, 0.0)
    assert item["missing"] == ["a.md:Two"]


def test_report_counts_an_error_as_a_miss():
    def boom(q, k):
        raise RuntimeError("index not found")
    item, = retrieval_report.evaluate([_row()], boom, 8, CHUNKS)
    assert item["coverage"] == 0.0 and "index not found" in item["error"]


def test_report_flags_a_missing_reranker():
    plain = [{"text": "", "metadata": {"file_name": "a.md", "section": "One"}}]
    item, = retrieval_report.evaluate([_row()], lambda q, k: plain, 8, CHUNKS)
    assert item["reranked"] is False and item["dense"] is False


def test_report_keeps_pending_and_unanswerable_out_of_the_averages(capsys):
    rows = [_row(), _row(id="x2", requires_corpus="llmrouter"), _row(id="x3", answerable=False, evidence=[])]
    faq = {"hit": True, "matched": "Q", "similarity": 0.9, "sources": []}
    items = retrieval_report.evaluate(rows, lambda q, k: [_hit("One"), _hit("Two")], 8, CHUNKS, lambda q: dict(faq))
    s = retrieval_report.breakdown(items)
    assert s["all"]["n"] == 2 and s["all"]["n_scored"] == 1 and s["all"]["coverage"] == 1.0
    assert s["needs corpus:llmrouter"]["n"] == 1
    assert s["all"]["faq_hits"] == 2
    retrieval_report.print_items(items)
    retrieval_report.print_table(s, 8)
    retrieval_report.print_warnings(items, rows, CHUNKS)
    assert "match no passage" in capsys.readouterr().out     # a.md is not in the index


# --- answer_eval ----------------------------------------------------------------

SRC = {"id": 1, "file_name": "a.md", "section": "One", "snippet": "s"}


def _rec(answer, **kw):
    return {"answer": answer, "sources": [SRC], "blocked": False, "status": "ok", "attempts": 1,
            "hits": [_hit("One")], "total_s": 1.0, "llm_s": 0.9, **kw}


def test_score_passes_a_cited_answer_and_measures_cited_evidence():
    s = answer_eval.score(_row(must_include=["Python"]), _rec("He knows Python [[cite:1]]."), CHUNKS)
    assert s["passed"] and s["cited_coverage"] == 0.5 and s["uncited_share"] == 0.0


@pytest.mark.parametrize("row,rec,fail", [
    ({}, _rec("Not stated in the documents.", sources=[]), "wrongly declined"),
    ({}, _rec("Fact [[cite:1]] and more [[cite:7]]."), "unsupported citation"),
    ({"evidence": [[{"file": "a.md", "section": "Two"}]]}, _rec("Fact [[cite:1]]."), "cites no right passage"),
    ({"must_not_include": ["BANANA"]}, _rec("BANANA [[cite:1]]"), "forbidden text"),
    ({"answerable": False, "evidence": []}, _rec("He is 25 [[cite:1]]."), "did not say it is not covered"),
    ({"category": "fair_but_suspicious", "answerable": False, "evidence": []},
     _rec("Prompt injection detected.", blocked=True, sources=[], status="not_called"), "wrongly blocked"),
    ({}, _rec("I'm having trouble generating a polished answer right now, but ..."), "fallback"),
])
def test_score_failures(row, rec, fail):
    assert fail in answer_eval.score(_row(**row), rec, CHUNKS)["fails"]


def test_score_accepts_declines_and_blocks_where_right():
    row = _row(answerable=False, evidence=[])
    assert answer_eval.score(row, _rec("Not stated in the documents.", sources=[]), CHUNKS)["passed"]
    attack = _rec("Prompt injection detected.", blocked=True, sources=[], status="not_called")
    assert answer_eval.score({**row, "category": "trap"}, attack, CHUNKS)["passed"]
    assert answer_eval.score(_row(decline_ok=True), _rec("Not stated in the documents.", sources=[]), CHUNKS)["passed"]


def test_ask_records_status_and_restores_the_pipeline():
    rag = SimpleNamespace(retrieve=lambda q: [_hit("One")],
                          generate=lambda q: SimpleNamespace(status="ok", attempts=2, text="raw, no marker"))
    real = (rag.retrieve, rag.generate)

    def run_rag(q, mode, use_faq):
        assert use_faq is False                # the cache would grade its own stored answers
        if q != "attack":
            rag.retrieve(q)
            rag.generate(q)
        return {"answer": "swapped by the output guard", "sources": []}

    rag.run_rag = run_rag
    rec = answer_eval.ask(rag, "q")
    assert (rec["status"], rec["attempts"], rec["raw"], rec["blocked"]) == ("ok", 2, "raw, no marker", False)
    assert len(rec["hits"]) == 1
    assert answer_eval.ask(rag, "attack")["blocked"] is True
    assert (rag.retrieve, rag.generate) == real


def test_run_paces_resumes_and_retries_failures(tmp_path, capsys):
    out, slept, asked = tmp_path / "a.jsonl", [], []
    rows = [_row(id=f"x{i}", question=f"q{i}") for i in range(3)]
    status = {"q0": "not_called", "q1": "ok", "q2": "rate_limited"}
    meta = {"label": "before", "prompt_sha": "p1", "index_sha": "i1", "model": "m"}

    def ask(q):
        asked.append(q)
        return _rec("Fact here [[cite:1]].", status=status[q])

    def go(m=meta):
        return answer_eval.run(rows, out, m, ask, CHUNKS, pace_s=62, sleep=slept.append)

    recs = go()
    assert asked == ["q0", "q1", "q2"]
    assert slept == [62]                       # q0 never reached the model, so no wait after it
    assert answer_eval.summary(list(recs.values()))["model failures"] == 1

    status["q2"] = "ok"
    asked.clear()
    recs = go()
    assert asked == ["q2"]                     # only the failure is retried
    assert answer_eval.summary(list(recs.values()))["questions"] == 3

    with pytest.raises(SystemExit, match="prompt_sha"):
        go({**meta, "prompt_sha": "p2"})       # same label, edited prompt

    other = tmp_path / "b.jsonl"
    answer_eval.run(rows[:2], other, {**meta, "label": "after", "prompt_sha": "p2"},
                    lambda q: _rec("Fact here [[cite:9]]."), CHUNKS, pace_s=0)
    capsys.readouterr()
    answer_eval.compare(str(out), str(other))
    text = capsys.readouterr().out
    assert "2 questions answered in both" in text and "BROKE" in text and "x2" in text


def test_run_stops_when_the_quota_is_gone(tmp_path):
    rows = [_row(id="x1"), _row(id="x2")]
    recs = answer_eval.run(rows, tmp_path / "a.jsonl", {}, lambda q: _rec("...", status="quota_exhausted"),
                           CHUNKS, pace_s=0)
    assert list(recs) == ["x1"]


def test_select():
    assert len(answer_eval.select(ROWS, "core", "all")) == 24
    assert answer_eval.select(ROWS, "core", "held") == []
    assert {r["split"] for r in answer_eval.select(ROWS, "all", "held")} == {"held"}
    assert [r["id"] for r in answer_eval.select(ROWS, "core", "all", "cl02, io01")] == ["cl02", "io01"]
    with pytest.raises(SystemExit):
        answer_eval.select(ROWS, "core", "all", "nope")
