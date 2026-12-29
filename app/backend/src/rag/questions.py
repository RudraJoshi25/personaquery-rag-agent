"""What kind of question is this? Decided from its words alone, without a model."""
from __future__ import annotations

import re

# The owner's name, with the spellings visitors try (rudhra, rudraa, rudras).
_NAME_RE = re.compile(r"\brj\b|\brud\w{0,2}ra\w?(?:['\u2019]?s)?\b|\bjoshi(?:['\u2019]?s)?\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\W\d_]+")
# Words that say nothing about WHICH facts are wanted. A question made only of
# these (and the name) is broad. "where", "when" and "know" are left out on
# purpose: "where is he" and "what does he know" ask for something specific.
_NO_TOPIC = frozenset("""
a an the and or of for to in on at with from by as if so up please pls hi hello hey ok
who whos what whats how is s re was are be been am do does did done can could would should will
he hes him his himself she her they them their this that these it you your yourself u i me my we us
tell say give describe introduce explain more some any all bit little just really actually exactly
kind like about anything everything something someone want need see hear
profile background summary summarise summarize summarised summarized sum introduction intro bio biography
story overview short version quick brief nutshell paragraph sentence sentences words one two three
living life career professional professionally person guy man candidate dude bloke human
why hire hiring good great any special unique impressive interesting
""".split())  # noqa: SIM905


def is_broad(question: str) -> bool:
    """True when the question asks about Rudra in general, not about a topic."""
    words = _WORD_RE.findall(_NAME_RE.sub(" ", question or "").lower())
    return all(w in _NO_TOPIC for w in words)


_AND_RE = re.compile(r"\band\b|[?;]\s*\w", re.IGNORECASE)


def is_two_part(question: str) -> bool:
    """"what did he study, and what has he built since?": one cached answer
    covers half of it. Rough on purpose; a wrong yes only costs the shortcut."""
    q = (question or "").strip()
    return len(q.split()) >= 7 and bool(_AND_RE.search(q))
