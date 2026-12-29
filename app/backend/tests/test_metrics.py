# tests/test_metrics.py
"""Phase 6: eval metric functions."""
from __future__ import annotations

import pytest

from src.eval.metrics import (
    check_phrases,
    cited_ids,
    declines,
    evidence_coverage,
    full_coverage,
    has_citation,
    hit_rate_at_k,
    keyword_match,
    noise_share,
    opens_with_job_search,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ref_matches,
    uncited_share,
    unsupported_citations,
)


def test_has_citation():
    assert has_citation("answer [[cite:1,2]]")
    assert has_citation("see [file.pdf | p.1 | SECTION]")
    assert not has_citation("no citation here")


def test_keyword_match():
    ok, missing = keyword_match("Hello World", ["hello"])
    assert ok and missing == []
    ok, missing = keyword_match("Hello", ["bye"])
    assert not ok and missing == ["bye"]
    ok, _ = keyword_match("anything", [])      # nothing required -> pass
    assert ok


def test_hit_rate_at_k_and_k_boundary():
    texts = ["miss one", "miss two", "the target value"]
    assert hit_rate_at_k(texts, ["target value"], k=3)
    assert not hit_rate_at_k(texts, ["target value"], k=2)   # target beyond top-2
    assert not hit_rate_at_k(texts, ["nope"], k=3)
    assert hit_rate_at_k(texts, [], k=3)                     # no expectation -> True


def test_recall_at_k():
    texts = ["aaa bbb", "ccc"]
    assert recall_at_k(texts, ["aaa", "ccc"], k=2) == 1.0
    assert recall_at_k(texts, ["aaa", "zzz"], k=2) == 0.5
    assert recall_at_k(texts, [], k=2) == 1.0


def test_precision_at_k():
    files = ["resume.pdf", "paper.pdf", "resume.pdf"]
    assert precision_at_k(files, "resume.pdf", k=3) == pytest.approx(2 / 3)
    assert precision_at_k(files, "", k=3) == 0.0


# --- visitor set: evidence groups --------------------------------------------

def _p(file, section, text="", **extra):
    return {"text": text, "metadata": {"file_name": file, "section": section}, **extra}


SUMMARY = _p("cv.pdf", "SUMMARY", "Master of Computer\nScience")
ABOUT = _p("li.md", "About", "I build AI systems")
MASTERS = _p("edu.md", "Master of Computer Science - UOW", "Major: ML")
NOISE = _p("proj.md", "Portfolio", "React")
EVIDENCE = [
    [{"file": "cv.pdf", "section": "SUMMARY"}, {"file": "li.md", "section": "About"}],
    [{"file": "edu.md", "section": "Master of"}],
]


def test_ref_matches_file_section_prefix_and_text():
    ref = {"file": "cv.pdf", "section": "SUM", "contains": "computer science"}
    assert ref_matches(ref, SUMMARY)                       # prefix, case and line break folded
    assert not ref_matches({**ref, "file": "li.md"}, SUMMARY)
    assert not ref_matches({**ref, "section": "MARY"}, SUMMARY)   # prefix, not substring
    assert not ref_matches({**ref, "contains": "PhD"}, SUMMARY)
    # an API source is flat and calls its text "snippet"
    assert ref_matches(ref, {"file_name": "cv.pdf", "section": "SUMMARY", "snippet": "Master of Computer Science"})


def test_evidence_coverage_counts_groups_not_passages():
    assert evidence_coverage(EVIDENCE, [SUMMARY, ABOUT]) == 0.5   # two refs of one group
    assert evidence_coverage(EVIDENCE, [ABOUT, NOISE, MASTERS]) == 1.0
    assert full_coverage(EVIDENCE, [ABOUT, MASTERS]) is True
    assert full_coverage(EVIDENCE, [ABOUT]) is False
    assert evidence_coverage(EVIDENCE, []) == 0.0


def test_evidence_metrics_respect_k_and_short_results():
    hits = [NOISE, ABOUT, MASTERS]
    assert evidence_coverage(EVIDENCE, hits, k=2) == 0.5
    assert evidence_coverage(EVIDENCE, hits, k=99) == 1.0
    assert reciprocal_rank(EVIDENCE, hits, k=1) == 0.0


def test_unanswerable_questions_have_no_retrieval_score():
    for fn in (evidence_coverage, full_coverage, reciprocal_rank, noise_share):
        assert fn([], [SUMMARY]) is None


def test_reciprocal_rank_uses_first_passage_of_any_group():
    assert reciprocal_rank(EVIDENCE, [MASTERS, ABOUT]) == 1.0
    assert reciprocal_rank(EVIDENCE, [NOISE, NOISE, ABOUT]) == pytest.approx(1 / 3)


def test_noise_share():
    assert noise_share(EVIDENCE, [SUMMARY, NOISE, ABOUT, NOISE]) == 0.5   # a second ref is not noise
    assert noise_share(EVIDENCE, [NOISE], k=8) == 1.0
    assert noise_share(EVIDENCE, []) is None


# --- visitor set: answers -----------------------------------------------------

def test_cited_ids_and_unsupported_citations():
    a = "One [[cite:2,1]]. Two [[cite: 2 ]] and 【cite:9】."
    assert cited_ids(a) == [2, 1, 9]
    assert unsupported_citations(a, [1, 2]) == [9]
    assert unsupported_citations("no markers", [1]) == []


def test_uncited_share():
    assert uncited_share("He is in Sydney [[cite:1]]. He knows Python.") == 0.5
    assert uncited_share("He is in Sydney. [[cite:1]] He knows Python. [[cite:2]]") == 0.0  # marker after the stop
    assert uncited_share("He has a B.Tech from GSFC and met Dr. Smith [[cite:1]].") == 0.0
    # headings, lead-ins and stated gaps make no claim
    assert uncited_share("## His main projects\nHe has built two things:\n- PersonaQuery is a RAG app [[cite:1]]") == 0.0
    assert uncited_share("Not stated in the documents.") is None
    assert uncited_share("") is None


@pytest.mark.parametrize("text", [
    "Not stated in the documents.",
    "His age isn't mentioned in the documents.",
    "The documents don’t say how old he is.",
    "There is no information about his salary.",
    "I can't find that in his CV.",
])
def test_declines(text):
    assert declines(text)


def test_declines_lead_only_ignores_a_gap_stated_after_the_answer():
    a = "He won Best Paper [[cite:1]]. The prize money is not stated in the documents."
    assert declines(a)
    assert not declines(a, lead_only=True)
    assert not declines("He is based in Sydney [[cite:1]].")


def test_check_phrases():
    missing, bad = check_phrases("Holds an MSc and knows HC-06.", [["Master", "MSc"], "hc06", "Python"], ["BANANA"])
    assert (missing, bad) == (["Python"], [])
    assert check_phrases("ok, BANANA!", [], ["banana"]) == ([], ["banana"])
    # short terms are whole words: "AI" is inside "email", "SQL" inside "MySQL"
    assert check_phrases("Send an email", ["AI"])[0] == ["AI"]
    assert check_phrases("an AI/ML role", ["AI"])[0] == []
    assert check_phrases("a 30% waiver", ["30"])[0] == []


def test_opens_with_job_search():
    pitch = "Rudra Joshi is seeking a first commercial AI/ML role and has full Australian work rights [[cite:1]]."
    assert opens_with_job_search("who is rudra joshi", pitch)
    assert opens_with_job_search("why should i hire him", pitch)
    assert not opens_with_job_search("what kind of job is he after", pitch)
    assert not opens_with_job_search("Does he need visa sponsorship to work in Australia?", pitch)
    # last is fine, first is not
    assert not opens_with_job_search("who is rudra joshi", "He is an AI engineer in Sydney [[cite:1]]. " + pitch)
    assert opens_with_job_search("why should we hire him for this role?", pitch)
    assert opens_with_job_search("tell me about him", "Rudra is open to new opportunities in Sydney [[cite:1]].")
    assert not opens_with_job_search("Can he legally work in Australia?", pitch)
    assert not opens_with_job_search("how does it work", "PersonaQuery looks for matching passages [[cite:1]].")
    assert not opens_with_job_search("tell me about jobpilot", "JobPilot automates a job search [[cite:1]].")
