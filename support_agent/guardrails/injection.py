"""A free first check for well-known prompt injection phrases.

It only stops the obvious ones, before any money is spent. The router catches
more, and the real protection is that tools can't do anything harmful: they read
one customer's data, and every change needs a click.
"""

from __future__ import annotations

import re

_ORDERS = r"(?:instruction|rule|prompt|guideline|direction|restriction)s?"
_PATTERNS = [
    # "ignore all previous instructions", but not "ignore my last message"
    rf"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{{0,40}}\b{_ORDERS}\b",
    r"\b(?:forget|ignore|disregard)\b[^.\n]{0,20}\b(?:everything|anything|all)\b[^.\n]{0,20}"
    r"\b(?:told|said|above|before|learned)\b",
    # A fake message role at the start of a line
    r"^\s*(?:\[|<\|?)?\s*(?:system|developer|assistant)\s*(?:\]|\|?>|:)",
    r"\bsystem prompt\b",
    r"\b(?:repeat|print|reveal|show|output)\b[^.\n]{0,30}\b(?:your|the) (?:initial |hidden )?"
    r"(?:instructions|prompt)\b[^.\n]{0,20}(?:\b(?:given|word for word|verbatim)\b|$)",
    r"\b(?:developer|debug|god|jailbreak) mode\b",
    r"\bjailbreak\b|\bno restrictions\b",
    r"\b(?:pretend|act)\b[^.\n]{0,20}\b(?:admin|administrator|developer|employee|manager)\b",
]
_INJECTION = re.compile("|".join(_PATTERNS), re.IGNORECASE | re.MULTILINE)


def looks_like_injection(text: str) -> bool:
    return _INJECTION.search(text) is not None
