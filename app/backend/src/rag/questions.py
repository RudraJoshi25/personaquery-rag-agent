"""What kind of question is this? Decided from its words alone, without a model."""
from __future__ import annotations

import re

# The owner's name, with the spellings visitors try (rudhra, rudraa, ruda, josi).
_NAME_RE = re.compile(r"\brj\b|\brud\w{0,2}ra\w?(?:['\u2019]?s)?\b|\b(?:rudr|ruda|rudar)\b"
                      r"|\b(?:joshi|joshy|josi)(?:['\u2019]?s)?\b", re.IGNORECASE)
# A year is a topic ("what did he do in 2022?"); other numbers are not.
_WORD_RE = re.compile(r"[^\W\d_]+|\d{4}")
# Words that say nothing about WHICH facts are wanted. A question made only of
# these (and the name) is broad. "where", "when" and "know" are left out on
# purpose: "where is he" and "what does he know" ask for something specific.
# So is "at": "what is he good at" wants skills.
_NO_TOPIC = frozenset("""
a an the and or of for to in on with from by as if so up out please pls hi hello hey ok mr
who whos what whats how is s re was are be been am do does did done can could would should will ll
he hes him his himself they them their this that these it you your yourself u i me my we us
tell say give describe introduce explain more some any all bit little just really actually exactly
kind like about abt anything everything something someone want need see hear
profile background summary summarise summarize summarised summarized sum introduction intro bio biography
story overview short version quick brief briefly nutshell gist tldr paragraph sentence sentences line words one two three
life career professional professionally person guy man candidate dude bloke
""".split())  # noqa: SIM905
# Broad too, but asking why RJ and not somebody else.
_PITCH = frozenset("""
why hire hiring interview pitch sell good great best special unique impressive interesting
stand stands apart different makes fit choose pick
""".split())  # noqa: SIM905

# Broad by its words, but about something else: the assistant itself, or how to
# get in touch.
_NOT_BROAD_RE = re.compile(r"^\W*(?:are|r) (?:you|u)\b|^\W*(?:is|am) (?:this|it|i)\b|\b(?:how|can|could)\b.*\b(?:hire|hiring|interview)\b",
                           re.IGNORECASE)


def _words(question: str) -> list[str]:
    rest = re.sub(r"\bfor (?:a )?living\b", " ", _NAME_RE.sub(" ", question or ""), flags=re.IGNORECASE)
    return _WORD_RE.findall(rest.lower())


def is_broad(question: str) -> bool:
    """True when the question asks about Rudra in general, not about a topic."""
    q = question or ""
    words = _words(q)
    if not words:
        return bool(_NAME_RE.search(q))
    return all(w in _NO_TOPIC or w in _PITCH for w in words) and not _NOT_BROAD_RE.search(q)


def is_pitch(question: str) -> bool:
    """For a broad question: "why should I hire him?", not "who is he?"."""
    words = _words(question)
    return any(w in _PITCH for w in words)


_SELL_RE = re.compile(r"\b(?:hire|hiring|sell|pitch|pick|choose)\b.{0,30}?(?:\bhim\b|" + _NAME_RE.pattern + r")",
                      re.IGNORECASE)


def asks_for_pitch(question: str) -> bool:
    """"sell me on him in two sentences": wants the case for Rudra, however it
    is worded. Narrower than is_pitch, which also hears "good at databases"."""
    return bool(_SELL_RE.search(question or "")) and not _NOT_BROAD_RE.search(question)


_LENGTH_RE = re.compile(r"\b(?:\d+|an?|one|two|three|four|five|ten|single)[ -](?:words?|sentences?|lines?|bullets?)\b",
                        re.IGNORECASE)


def asks_for_length(question: str) -> bool:
    """"in two sentences", "3 words": a saved answer has one length."""
    return bool(_LENGTH_RE.search(question or ""))


# A saved answer to "What languages does he know?" is wrong for "What languages
# doesn't he know?", and the two embed almost alike.
_NEGATION_RE = re.compile(r"n['\u2019]t\b|\b(?:not|never|without|isnt|doesnt|didnt|cant|hasnt)\b", re.IGNORECASE)


def is_negated(question: str) -> bool:
    return bool(_NEGATION_RE.search(question or ""))


_AND_RE = re.compile(r"\band\b|&|[?;]\s*\w", re.IGNORECASE)


def is_two_part(question: str) -> bool:
    """"what did he study, and what has he built since?": one cached answer
    covers half of it. Rough on purpose; a wrong yes only costs the shortcut."""
    q = (question or "").strip()
    return len(q.split()) >= 5 and bool(_AND_RE.search(q))
