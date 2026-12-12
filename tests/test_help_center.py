"""The help pages must state the store's rules, and never contradict them."""

from __future__ import annotations

import re
from pathlib import Path

import pdfplumber
import pytest
from bs4 import BeautifulSoup

from data.help_center.make_pdfs import PAGES, build_pdf
from data.seed.generate_data import CATALOG
from support_agent.guardrails import policy

HELP_DIR = Path(__file__).parent.parent / "data" / "help_center"
FILES = sorted(p for p in HELP_DIR.iterdir() if p.suffix in {".md", ".html", ".pdf"})


def _text(path: Path) -> str:
    """Page text without markup, with whitespace collapsed."""
    if path.suffix == ".pdf":
        with pdfplumber.open(path) as pdf:
            text = " ".join(page.extract_text() for page in pdf.pages)
    elif path.suffix == ".html":
        text = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser").get_text(" ")
    else:
        text = path.read_text(encoding="utf-8").replace("**", "")
    return re.sub(r"\s+", " ", text)


TEXTS = {path.stem: _text(path) for path in FILES}


def test_there_are_twenty_pages_in_three_formats() -> None:
    counts = {suffix: sum(p.suffix == suffix for p in FILES) for suffix in (".md", ".html", ".pdf")}
    assert counts == {".md": 14, ".html": 4, ".pdf": 2}


@pytest.mark.parametrize(
    ("page", "statement"),
    [
        ("refund-policy", f"within {policy.REFUND_WINDOW_DAYS} days of delivery"),
        ("refund-policy", f"{policy.ELECTRONICS_WINDOW_DAYS} days of delivery"),
        ("refund-policy", "one refund"),
        ("refund-policy", "never refund more than you paid"),
        (
            "refund-policy",
            f"Refunds of more than ${policy.APPROVAL_ABOVE:.0f} are checked by a member",
        ),
        ("electronics-returns", f"{policy.ELECTRONICS_WINDOW_DAYS} days of delivery"),
        ("final-sale", "can't be refunded"),
        ("cancel-order", "hasn't shipped yet for a full refund"),
        ("late-or-lost-packages", f"no tracking update for {policy.LOST_AFTER_DAYS} days or more"),
    ],
)
def test_each_business_rule_is_stated(page: str, statement: str) -> None:
    """The numbers come from policy.py, so the pages and the code can't drift apart."""
    assert statement in TEXTS[page]


def test_products_with_a_plug_are_sorted_like_in_the_catalog() -> None:
    """The refund window depends on it, and "electronics" alone is open to argument."""
    page = TEXTS["electronics-returns"].lower()
    electronics, appliances = page.split("count as household products")[0].rsplit(". ", 1)
    categories = {name: category for name, category, _, _ in CATALOG}
    for product, word in [
        ("Espresso machine", "coffee machines"),
        ("Stand mixer", "mixers"),
        ("Desk lamp", "lamps"),
        ("Hair dryer", "hair dryers"),
    ]:
        assert categories[product] != "electronics"
        assert word in appliances
    for product, word in [
        ("Wireless headphones", "headphones"),
        ("Bluetooth speaker", "speakers"),
        ("Refurbished e-reader", "e-readers"),
        ("Mechanical keyboard", "keyboards"),
    ]:
        assert categories[product] == "electronics"
        assert word in electronics


def test_no_page_gives_another_delivery_window() -> None:
    """30 and 15 are the refund windows; 7 is the time to report damage."""
    for page, text in TEXTS.items():
        windows = {int(n) for n in re.findall(r"(\d+) days (?:of|from) delivery", text)}
        assert windows <= {7, 15, 30}, page


def test_links_between_pages_work() -> None:
    for path in FILES:
        if path.suffix == ".pdf":
            continue
        for target in re.findall(r"/help/([a-z-]+)", path.read_text(encoding="utf-8")):
            assert target in TEXTS, f"{path.name} links to a missing page: {target}"


def test_pdf_tables_can_be_read_back() -> None:
    with pdfplumber.open(HELP_DIR / "shipping-rates.pdf") as pdf:
        domestic, international = pdf.pages[0].extract_tables()
    assert domestic[2] == ["Express", "2 business days", "$12.99", "$9.99"]
    assert international[1] == ["Canada", "6 to 10 business days", "$14.99", "$2.00"]

    with pdfplumber.open(HELP_DIR / "warranty-coverage.pdf") as pdf:
        (coverage,) = pdf.pages[0].extract_tables()
    lengths = {row[0].replace("\n", " "): row[1] for row in coverage[1:]}
    assert lengths["Refurbished electronics"] == "6 months"
    assert lengths["Clothing"] == "90 days"


@pytest.mark.parametrize("name", PAGES)
def test_committed_pdfs_match_their_source(name: str) -> None:
    assert (HELP_DIR / name).read_bytes() == build_pdf(*PAGES[name])
