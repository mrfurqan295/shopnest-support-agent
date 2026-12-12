"""Removes personal data from text before it is logged or traced.

Regular expressions catch the fixed formats. They don't catch names, so nothing
that is logged or traced should contain a name in the first place.
"""

from __future__ import annotations

import logging
import re

# The lookbehind starts the search once per word. Without it, one very long word takes seconds.
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Up to three separators between digits: spaces, dots, slashes and every kind of dash.
_GAP = r"[ \t\u00a0\u202f./\u2010-\u2015-]{0,3}"
_CARD = re.compile(rf"(?<![\w-])\d(?:{_GAP}\d){{12,18}}(?![\w-])")
_PHONE = re.compile(
    r"(?<![\w-])(?:"
    r"\+\d{1,3}[ .-]?\(?\d{1,4}\)?(?:[ .-]?\d{2,4}){2,3}"  # +92 300 1234567
    r"|\(\d{3}\) ?\d{3}[ .-]?\d{4}"  # (212) 555-0143
    r"|\d{3}[ .-]?\d{3}[ .-]?\d{4}"  # 212-555-0143 or 2125550143
    r"|0\d{10}"  # 03001234567
    r")(?![\w-])"
)
_STREET = (
    r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Terrace"
    r"|Place|Pl|Way|Square|Sq)"
)
_ADDRESS = re.compile(
    r"\b\d{1,6} (?:"
    r"[A-Z][\w.' ]{2,60}, [A-Z][\w.' -]{1,40}, [A-Z]{2} \d{5}(?:-\d{4})?"  # up to the ZIP code
    rf"|(?:[A-Z][\w']+ ){{1,3}}{_STREET}\b"  # just the street
    # Typed in a hurry. Only words that are hardly ever anything but a street.
    r"|(?:(?!days?\b)[a-z']+ ){1,2}(?:street|avenue|boulevard|lane|terrace)\b"
    r")"
)


def redact(text: str) -> str:
    """Replace emails, card numbers, phone numbers and postal addresses."""
    text = _EMAIL.sub("[email]", text)
    text = redact_cards(text)
    text = _PHONE.sub("[phone]", text)
    return _ADDRESS.sub("[address]", text)


def redact_cards(text: str) -> str:
    """Replace only card numbers. Runs on every message before the model sees it."""
    return _CARD.sub(lambda match: "[card]" if _is_card(match.group()) else match.group(), text)


def _is_card(candidate: str) -> bool:
    """The Luhn check digit, which every real card number has."""
    digits = [int(char) for char in candidate if char.isdigit()]
    doubled = [sum(divmod(digit * 2, 10)) for digit in digits[-2::-2]]
    return (sum(digits[-1::-2]) + sum(doubled)) % 10 == 0


class RedactingFormatter(logging.Formatter):
    """Redacts the finished log line, so arguments and tracebacks are covered too."""

    def __init__(self, inner: logging.Formatter) -> None:
        super().__init__()
        self._inner = inner

    def format(self, record: logging.LogRecord) -> str:
        return redact(self._inner.format(record))
