"""Help pages become sections, and table rows become readable sentences."""

from __future__ import annotations

from pathlib import Path

import pytest

from support_agent.ingest.parse import parse_file, parse_folder
from support_agent.schemas import Section

HELP_DIR = Path(__file__).parent.parent / "data" / "help_center"


def _sections(name: str) -> dict[str, Section]:
    return {section.title: section for section in parse_file(HELP_DIR / name)}


def test_markdown_headings_become_sections() -> None:
    sections = _sections("refund-policy.md")
    assert list(sections) == [
        "How long you have",
        "What we can't refund",
        "How much you get back",
        "One refund per order",
        "Refunds over $200",
    ]
    first = sections["How long you have"]
    assert (first.doc, first.doc_title) == ("refund-policy", "Refund policy")
    assert (first.category, first.url) == ("returns", "/help/refund-policy")
    assert first.key == "refund-policy#How long you have"


def test_markdown_syntax_is_removed_but_lists_are_kept() -> None:
    text = _sections("refund-policy.md")["What we can't refund"].text
    assert "- Items marked Final sale. See Final sale items." in text
    assert "**" not in text
    assert "](" not in text


def test_a_markdown_table_row_carries_its_column_names() -> None:
    text = _sections("refund-timing.md")["After we receive your return"].text
    assert "Payment method: PayPal; Time after we approve the refund: 1 to 3 business days" in text
    assert "|" not in text


def test_html_keeps_the_content_and_drops_menus() -> None:
    sections = _sections("contact-us.html")
    assert list(sections) == ["Support chat", "Talk to a person", "Complaints"]
    assert sections["Complaints"].category == "support"
    assert sections["Complaints"].url == "/help/contact-us"
    everything = " ".join(section.text for section in sections.values())
    assert "Home" not in everything
    assert "ShopNest Help Center" not in everything


def test_an_html_table_row_carries_its_column_names() -> None:
    text = _sections("contact-us.html")["Talk to a person"].text
    assert "Day: Saturday; Hours (Eastern time): 10 am to 4 pm" in text


def test_html_inline_tags_do_not_split_sentences() -> None:
    text = _sections("account-and-privacy.html")["Reset your password"].text
    assert "Choose Forgot password on the sign-in page." in text


def test_html_lists_are_kept() -> None:
    text = _sections("warranty.html")["What it doesn't cover"].text
    assert "- Accidents, such as drops, spills and cracked screens" in text


def test_pdf_headings_and_tables() -> None:
    sections = _sections("shipping-rates.pdf")
    assert list(sections) == [
        "Shipping rates",
        "Rates inside the United States",
        "International rates",
    ]
    domestic = sections["Rates inside the United States"]
    assert (domestic.category, domestic.url) == ("shipping", "/help/shipping-rates")
    assert (
        "Method: Express; Delivery time: 2 business days; "
        "Order under $50: $12.99; Order of $50 or more: $9.99"
    ) in domestic.text
    assert "Alaska and Hawaii" in domestic.text
    assert "Canada" not in domestic.text


def test_pdf_table_text_appears_only_once() -> None:
    """Page text also contains the table's words, so a naive parser doubles them."""
    text = _sections("shipping-rates.pdf")["Rates inside the United States"].text
    assert text.count("$12.99") == 1


def test_pdf_cells_that_wrap_are_joined() -> None:
    text = _sections("warranty-coverage.pdf")["Warranty length by product type"].text
    assert "Product type: Refurbished electronics; Length: 6 months" in text


def test_the_whole_help_center_parses() -> None:
    sections = parse_folder(HELP_DIR)
    assert len({section.doc for section in sections}) == 20
    keys = [section.key for section in sections]
    assert len(set(keys)) == len(keys)
    assert all(section.text.strip() for section in sections)


def test_an_unknown_file_type_is_rejected(tmp_path: Path) -> None:
    page = tmp_path / "page.docx"
    page.write_text("x")
    with pytest.raises(ValueError, match="docx"):
        parse_file(page)
