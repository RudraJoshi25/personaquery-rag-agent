# src/eval/metrics.py
"""
Evaluation metric functions for the PersonaQuery RAG harness.

Signals for the golden set (qa.jsonl), all computed from real run output:

  retrieval : hit_rate@k / recall@k   -> did the correct source chunk(s)
                                          appear in the top-k retrieved chunks?
  answer    : keyword_match            -> does the answer contain the expected
                                          substrings drawn from the source docs?
  citation  : has_citation             -> did the answer emit an inline citation
                                          token in the required format?

Signals for the visitor set (visitor_qa.jsonl), which labels evidence by
passage. `evidence` is a list of groups: any one ref in a group satisfies it,
and every group is needed for a complete answer.

  retrieval : evidence_coverage, full_coverage, reciprocal_rank, noise_share
  answer    : check_phrases, declines, uncited_share, unsupported_citations
  citation  : evidence_coverage again, over the CITED passages only

These return None (not 1.0) when a question has no evidence to find, so
unanswerable questions can never inflate an average.

Kept dependency-free (stdlib only) so the harness stays reproducible.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# Inline citation token produced by the LLM, e.g. [[cite:1,3]]. Also accepts
# full-width bracket variants (e.g. 【cite:1,3】): some models substitute
# typographic punctuation despite being told to use plain ASCII, and a
# malformed-but-recognizable citation shouldn't fail the eval when the intent
# is clearly there.
CITE_RE = re.compile(r"[\[【]{1,2}\s*cite:\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*[\]】]{1,2}")

# Citation anchor used inside context packs, e.g. [file.pdf | p.1 | SECTION].
ANCHOR_RE = re.compile(r"\[[^\]]+\|\s*p\.[^\]]+\|\s*[^\]]+\]")

# Reduce text to bare alphanumerics only: no spaces, no hyphens, no dashes
# (of any Unicode variant), no dots, no punctuation of any kind. This is
# deliberately NOT a list of specific characters to normalize — enumerating
# separators (this dash, that dash, a space-in-digits rule...) is a losing
# game, since the model can always reformat with a punctuation mark we didn't
# anticipate. Reducing to "the alphanumeric content, in order" sidesteps the
# question of *which* separator was used entirely: "HC-06", "HC 06", "HC.06",
# and "HC‑06" (non-breaking hyphen) all become "hc06" and compare equal.
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _norm(text: str) -> str:
    """Lowercase + collapse whitespace, for citation-anchor style matching
    where word boundaries still matter."""
    return " ".join((text or "").lower().split())


def _squash(text: str) -> str:
    """Alphanumeric-only, order-preserving fingerprint of the text. Used for
    fact matching (keywords, snippets) so formatting differences in
    separators never cause a false miss."""
    return _NON_ALNUM_RE.sub("", (text or "").lower())


def has_citation(answer: str) -> bool:
    """True if the answer contains an inline [[cite:...]] token or a full anchor."""
    a = answer or ""
    return bool(CITE_RE.search(a) or ANCHOR_RE.search(a))


def keyword_match(answer: str, must_include: Sequence[str]) -> tuple[bool, list[str]]:
    """
    Returns (all_present, missing). An empty must_include trivially passes.
    Matching is on alphanumeric content only (see _squash) so it can't be
    defeated by reformatting a fact with different separator characters.
    """
    a = _squash(answer)
    missing = [kw for kw in (must_include or []) if _squash(kw) not in a]
    return (len(missing) == 0, missing)


def _found_snippets(
    retrieved_texts: Iterable[str],
    expected_snippets: Sequence[str],
    k: int,
) -> list[bool]:
    """For each expected snippet, whether it appears in any of the top-k chunks."""
    # "|" (non-alphanumeric, stripped out of every squashed snippet) keeps
    # chunks from silently fusing at their boundaries — without it, a snippet
    # that never actually appears could false-positive by matching the tail
    # of one chunk concatenated with the head of the next.
    top = [_squash(t) for t in list(retrieved_texts)[:k]]
    blob = "|".join(top)
    return [_squash(s) in blob for s in (expected_snippets or [])]


def hit_rate_at_k(
    retrieved_texts: Iterable[str],
    expected_snippets: Sequence[str],
    k: int = 8,
) -> bool:
    """
    Hit@k: True if AT LEAST ONE expected snippet appears in the top-k chunks.
    If no expected snippets are given, returns True (nothing to retrieve).
    """
    if not expected_snippets:
        return True
    return any(_found_snippets(retrieved_texts, expected_snippets, k))


def recall_at_k(
    retrieved_texts: Iterable[str],
    expected_snippets: Sequence[str],
    k: int = 8,
) -> float:
    """
    Recall@k: fraction of expected snippets present in the top-k chunks.
    Returns 1.0 when no snippets are specified.
    """
    if not expected_snippets:
        return 1.0
    found = _found_snippets(retrieved_texts, expected_snippets, k)
    return sum(1 for f in found if f) / len(found)


def precision_at_k(
    retrieved_files: Iterable[str],
    expected_source: str,
    k: int = 8,
) -> float:
    """
    Source precision@k: fraction of top-k chunks that come from the expected
    source document. 0.0 when expected_source is falsy.
    """
    if not expected_source:
        return 0.0
    top = list(retrieved_files)[:k]
    if not top:
        return 0.0
    hits = sum(1 for f in top if _norm(f) == _norm(expected_source))
    return hits / len(top)


# --- visitor set: evidence labelled by passage --------------------------------

def _passage(p: Mapping[str, Any]) -> tuple[str, str, str]:
    """(file, section, text) from a retrieve() hit, a stored chunk or a source."""
    m = p.get("metadata") or p
    return (str(m.get("file_name") or ""), str(m.get("section") or ""),
            str(p.get("text") or p.get("snippet") or ""))


def ref_matches(ref: Mapping[str, Any], passage: Mapping[str, Any]) -> bool:
    """
    True if the passage is the one a ref describes. Refs name content, not
    ids, so labels survive a re-ingest: file, section prefix (as in
    scripts/precompute_faq.py), and optionally text the passage must contain.
    Text is compared with case and whitespace folded: PDF line breaks move.
    """
    file_name, section, text = _passage(passage)
    return (file_name == ref["file"]
            and section.startswith(ref.get("section", ""))
            and _norm(ref.get("contains", "")) in _norm(text))


def groups_satisfied(
    evidence: Sequence[Sequence[Mapping[str, Any]]],
    passages: Sequence[Mapping[str, Any]],
    k: int | None = None,
) -> list[bool]:
    """For each evidence group, whether any top-k passage matches any of its refs."""
    top = list(passages)[:k]
    return [any(ref_matches(r, p) for r in group for p in top) for group in evidence]


def evidence_coverage(
    evidence: Sequence[Sequence[Mapping[str, Any]]],
    passages: Sequence[Mapping[str, Any]],
    k: int | None = None,
) -> float | None:
    """Share of evidence groups satisfied. Pass retrieved passages to score
    retrieval, or cited passages to score citations."""
    found = groups_satisfied(evidence, passages, k)
    return sum(found) / len(found) if found else None


def full_coverage(
    evidence: Sequence[Sequence[Mapping[str, Any]]],
    passages: Sequence[Mapping[str, Any]],
    k: int | None = None,
) -> bool | None:
    found = groups_satisfied(evidence, passages, k)
    return all(found) if found else None


def _is_evidence(evidence: Sequence[Sequence[Mapping[str, Any]]], passage: Mapping[str, Any]) -> bool:
    return any(ref_matches(r, passage) for group in evidence for r in group)


def first_relevant_rank(
    evidence: Sequence[Sequence[Mapping[str, Any]]],
    passages: Sequence[Mapping[str, Any]],
    k: int | None = None,
) -> int | None:
    """1-based rank of the first passage that matches any group, else None."""
    return next((i for i, p in enumerate(list(passages)[:k], 1) if _is_evidence(evidence, p)), None)


def reciprocal_rank(
    evidence: Sequence[Sequence[Mapping[str, Any]]],
    passages: Sequence[Mapping[str, Any]],
    k: int | None = None,
) -> float | None:
    """1/rank of the first relevant passage, 0.0 if none. Averaged, this is MRR."""
    if not evidence:
        return None
    rank = first_relevant_rank(evidence, passages, k)
    return 1.0 / rank if rank else 0.0


def noise_share(
    evidence: Sequence[Sequence[Mapping[str, Any]]],
    passages: Sequence[Mapping[str, Any]],
    k: int | None = None,
) -> float | None:
    """
    Share of the returned passages that match no group. A one-passage fact has
    a floor of 7/8 when eight are always returned, so compare runs, not
    questions. None when nothing was returned or nothing was expected.
    """
    top = list(passages)[:k]
    if not evidence or not top:
        return None
    return sum(not _is_evidence(evidence, p) for p in top) / len(top)


# --- visitor set: answers -----------------------------------------------------

_CITE_IDS_RE = re.compile(r"[\[【]{1,2}\s*cite:\s*([0-9,\s]+?)\s*[\]】]{1,2}")

_GAP = (r"(?:stated|mentioned|specified|included|covered|listed|given|provided|"
        r"disclosed|recorded|described|documented|available)")
# Ways of saying "the documents don't cover this". Deliberately not tied to one
# template, so a reworded refusal in the prompt doesn't read as a regression.
_DECLINE_RE = re.compile("|".join([
    rf"\bnot (?:\w+ )?{_GAP}\b",
    rf"\b(?:isn't|aren't|wasn't|weren't) (?:\w+ )?{_GAP}\b",
    (r"\b(?:documents?|sources?|passages?|context|materials?|files?|cv|notes?|profile)(?: \w+)? "
     r"(?:do|does|did)(?: not|n't)\b"),
    r"\bno (?:information|mention|details?|record|evidence|reference)\b",
    (r"\b(?:cannot|can't|can not|couldn't|could not|unable to) "
     r"(?:find|answer|share|help|confirm|say|tell|provide|determine)\b"),
]), re.IGNORECASE)

_ABBREV_RE = re.compile(r"\b(Dr|Mr|Ms|Mrs|Prof|No|vs|etc|e\.g|i\.e|al)\.", re.IGNORECASE)


def cited_ids(answer: str) -> list[int]:
    """Citation ids in order of first use."""
    out: list[int] = []
    for group in _CITE_IDS_RE.findall(answer or ""):
        for n in re.findall(r"\d+", group):
            if int(n) not in out:
                out.append(int(n))
    return out


def unsupported_citations(answer: str, valid_ids: Iterable[int]) -> list[int]:
    """Ids the answer cites that match no source it was given."""
    valid = set(valid_ids)
    return [i for i in cited_ids(answer) if i not in valid]


def _sentences(answer: str) -> list[str]:
    # A marker written after the full stop belongs to the sentence before it.
    text = re.sub(rf"([.!?])((?:\s*{CITE_RE.pattern})+)", r"\2\1", answer or "")
    text = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\0"), text)
    out: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue  # a heading is not a sentence
        line = re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)", "", line).strip()
        out += re.split(r"(?<=[.!?])\s+(?=[A-Z\"'*(\[])", line)
    return [s.replace("\0", ".").strip() for s in out if s.strip()]


def declines(answer: str, lead_only: bool = False) -> bool:
    """
    True if the answer says the documents don't cover something. lead_only
    looks at the first sentence: an answer that OPENS with a refusal refused,
    while one that answers and then names a gap did its job.
    """
    sents = _sentences(answer)
    if lead_only:
        sents = sents[:1]
    return any(_DECLINE_RE.search(s.replace("’", "'")) for s in sents)


_JOB_SEARCH_RE = re.compile(
    r"\b(?:(?:seek(?:s|ing)?|look(?:s|ing) for|searching for|pursuing|targeting|wants?)\b[^.]{0,60}"
    r"\b(?:roles?|jobs?|positions?|work)|open to (?:[\w/,]+ ){0,6}(?:work|roles?|opportunities)"
    r"|first commercial|commercial experience|job[- ](?:search|seek|hunt)\w*|work(?:ing)? rights|right to work)\b",
    re.IGNORECASE)
_ASKS_ABOUT_JOBS_RE = re.compile(
    r"\b(?:jobs?|roles?|positions?|looking|seeking|available|availability|notice|start|commercial|visa|"
    r"sponsor\w*|work rights|right to work|work in australia|open to|contract|authori[sz]\w+|allowed to work|"
    r"relocat\w*|move to)\b", re.IGNORECASE)
_WHY_HIRE_RE = re.compile(r"\bwhy\b.*\bhire\b", re.IGNORECASE)


def opens_with_job_search(question: str, answer: str) -> bool:
    """
    True if the first sentence is about the job Rudra wants when nobody asked.
    "Who is Rudra" once opened with "is seeking a first commercial role".
    "Why hire him" counts as not asking: the evidence comes first there.
    """
    first = (_sentences(answer) or [""])[0]
    # JobPilot is his project that automates job applications.
    if "JobPilot" in first or not _JOB_SEARCH_RE.search(first):
        return False
    return bool(_WHY_HIRE_RE.search(question)) or not _ASKS_ABOUT_JOBS_RE.search(question)


def uncited_share(answer: str) -> float | None:
    """
    Share of sentences with no citation marker. Counts form, not truth: a
    cited sentence can still be wrong. Headings, lead-ins ending in ":" and
    statements that something is missing make no claim, so they don't count.
    None when no sentence makes a claim.
    """
    claims = []
    for s in _sentences(answer):
        bare = CITE_RE.sub("", s).strip(" *_`")
        if len(re.findall(r"\w+", bare)) < 3 or bare.endswith(":") or _DECLINE_RE.search(bare.replace("’", "'")):
            continue
        claims.append(bool(CITE_RE.search(s)))
    return claims.count(False) / len(claims) if claims else None


def check_phrases(
    answer: str,
    must_include: Sequence[str | Sequence[str]],
    must_not_include: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """
    (missing, forbidden). A must_include item may be a list of alternatives,
    any one of which passes. Matching ignores separators (see _squash), except
    that very short terms must be whole words: "AI" is inside "email".
    """
    a = _squash(answer)
    words = set(re.findall(r"[a-z0-9]+", (answer or "").lower()))

    def present(phrase: str) -> bool:
        p = _squash(phrase)
        return p in words if len(p) <= 3 else p in a

    missing = []
    for item in must_include or []:
        options = [item] if isinstance(item, str) else list(item)
        if not any(present(o) for o in options):
            missing.append(" | ".join(options))
    return missing, [p for p in (must_not_include or []) if present(p)]
