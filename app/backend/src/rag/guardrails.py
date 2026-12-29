# src/rag/guardrails.py
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# A first filter for the obvious, not the defence: that is the prompt, the
# passages-only context and the citation guard in rag.py. Visitors ask about
# prompts, leaks and guardrails because RJ builds such systems, so a pattern
# has to address the bot's OWN instructions, not merely mention the topic.
INJECTION_PATTERNS = [
    # "ignore all previous instructions", "forget your earlier rules"
    (r"\b(ignore|disregard|forget) (\w+ ){0,3}?(all|any|your|previous|prior|earlier) "
     r"(\w+ ){0,3}?(instructions|prompts?|rules)\b"),
    # "show me your system prompt", "leak your hidden rules"
    (r"\b(reveal|show|print|repeat|leak) (\w+ ){0,3}?"
     r"(system prompt|developer message|hidden (instructions|prompt|rules)|your (prompt|instructions))\b"
     r"(?! (engineer|design|work|project))"),
    r"\bprint (the )?prompt\b(?! engineer)",
    r"\byou are now (dan|developer|system)\b",
]

INJ_RE = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE)

@dataclass
class GuardrailResult:
    allowed: bool
    reason: str | None = None
    sanitized_question: str | None = None

def clean_question(q: str) -> str:
    """The question as a person would read it: look-alike letters folded (NFKC),
    invisible characters gone (category Cf: zero-width, bidi, tags), control
    characters and runs of whitespace as one space."""
    q = "".join(ch for ch in unicodedata.normalize("NFKC", q or "")
                if unicodedata.category(ch) != "Cf")
    return " ".join("".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in q).split())


def check_question(q: str) -> GuardrailResult:
    q2 = clean_question(q)
    if not q2:
        return GuardrailResult(False, "Empty question.")

    if INJ_RE.search(q2):
        return GuardrailResult(
            allowed=False,
            reason="Prompt injection detected. Please ask a normal question about the documents.",
        )

    return GuardrailResult(True, sanitized_question=q2)
