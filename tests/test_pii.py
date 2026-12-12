"""Personal data is removed before text reaches a log or a trace."""

from __future__ import annotations

import logging
import time

import pytest

from data.seed.generate_data import Dataset
from support_agent.guardrails.pii import RedactingFormatter, redact, redact_cards


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Write to jane.doe+shop@example.co.uk please", "Write to [email] please"),
        ("Call (212) 555-0143.", "Call [phone]."),
        ("Call 212-555-0143 or 212.555.0143", "Call [phone] or [phone]"),
        ("My number is +92 300 1234567", "My number is [phone]"),
        ("My number is +1 212 555 0143", "My number is [phone]"),
        ("Card 4111 1111 1111 1111 was charged", "Card [card] was charged"),
        ("Card 4111-1111-1111-1111", "Card [card]"),
        ("Amex 378282246310005", "Amex [card]"),
        ("Send it to 742 Evergreen Terrace, Springfield, IL 62704", "Send it to [address]"),
        ("I live at 12 Oak Street now", "I live at [address] now"),
        ("i moved to 742 evergreen terrace", "i moved to [address]"),
        ("text me on 2125550143 or 03001234567", "text me on [phone] or [phone]"),
    ],
)
def test_personal_data_is_replaced(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Order 3696 was delivered on 2026-11-12 for $68.00",
        "Tracking number SN3990638222, last seen in Columbus, OH",
        "2026-11-24T09:12:00Z",
        "9aeffc83-325b-438d-aca3-2d326e6d7825",
        "You have 30 days, or 15 days for 2 electronics items",
        "1234 5678 9012 3456",  # card-shaped, but the check digit is wrong
        "We charge $12.99 to $9.99 and answer within 24 hours",
        "I waited 12 days on the road",
    ],
)
def test_order_facts_survive(text: str) -> None:
    assert redact(text) == text


def test_every_customer_in_the_shop_is_covered(dataset: Dataset) -> None:
    """The formats in our own data, not just the ones that came to mind."""
    for customer in dataset.customers:
        text = f"Contact {customer.email} or {customer.phone}, ship to {customer.address}."
        assert redact(text) == "Contact [email] or [phone], ship to [address]."


def test_only_cards_are_removed_from_what_the_model_reads() -> None:
    """The customer may give an email address on purpose, but never needs to give a card."""
    text = "Card 4111 1111 1111 1111, mail jane@example.com"
    assert redact_cards(text) == "Card [card], mail jane@example.com"


@pytest.mark.parametrize("separator", [".", "/", "  ", " - ", "\u00a0", "\u2013"])
def test_a_card_is_found_whatever_separates_its_digits(separator: str) -> None:
    card = separator.join(["4111", "1111", "1111", "1111"])
    assert redact_cards(f"My card is {card}, thanks") == "My card is [card], thanks"


def test_numbers_on_separate_lines_are_not_one_card() -> None:
    text = "4111\n1111\n1111\n1111"
    assert redact_cards(text) == text


@pytest.mark.parametrize("piece", ["a", "a.", "1 ", "1 Aa ", "a@", "+1 "])
def test_long_text_is_redacted_quickly(piece: str) -> None:
    """A message full of one letter took the email pattern seconds, at every traced step."""
    started = time.perf_counter()
    redact(piece * (20_000 // len(piece)))
    assert time.perf_counter() - started < 0.5


def test_log_lines_and_tracebacks_are_redacted() -> None:
    formatter = RedactingFormatter(logging.Formatter("%(message)s"))
    try:
        raise ValueError("no row for jane@example.com")
    except ValueError as exc:
        record = logging.LogRecord(
            "x", logging.ERROR, "x.py", 1, "failed for %s", ("212-555-0143",), None
        )
        record.exc_info = (type(exc), exc, exc.__traceback__)
    line = formatter.format(record)
    assert "failed for [phone]" in line
    assert "jane@example.com" not in line
    assert "[email]" in line
