"""The eval questions must point at sections that exist, or every mode looks bad."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from data.seed.catalog import read_items
from evals.dataset import load_product_cases, load_rag_cases
from support_agent.ingest.parse import parse_folder

HELP_DIR = Path(__file__).parent.parent / "data" / "help_center"
CASES = load_rag_cases()


def test_every_expected_section_exists() -> None:
    keys = {section.key for section in parse_folder(HELP_DIR)}
    for case in CASES:
        assert set(case.expected_sections) <= keys, case.id


def test_ids_and_questions_are_unique() -> None:
    assert len({case.id for case in CASES}) == len(CASES)
    assert len({case.question for case in CASES}) == len(CASES)


def test_there_are_enough_cases_of_each_kind() -> None:
    kinds = Counter(case.kind for case in CASES)
    assert sum(kinds.values()) - kinds["not_covered"] >= 35
    assert kinds["typo"] >= 2
    assert kinds["table"] >= 6
    assert kinds["follow_up"] >= 8
    assert kinds["not_covered"] >= 5


def test_only_follow_ups_have_a_history() -> None:
    for case in CASES:
        assert bool(case.history) == (case.kind == "follow_up"), case.id
        assert bool(case.expected_sections) == (case.kind != "not_covered"), case.id


def test_every_product_question_has_a_right_answer() -> None:
    items = read_items()
    for case in load_product_cases():
        assert any(case.fits(item) for item in items), case.id
