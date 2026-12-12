"""Retrieval metrics on rankings small enough to check by hand."""

from __future__ import annotations

import pytest

from evals.metrics import hit_rate, mean_reciprocal_rank, reciprocal_rank


def test_reciprocal_rank_uses_the_first_expected_section() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1
    assert reciprocal_rank(["a", "b", "c"], {"b", "c"}) == 1 / 2
    assert reciprocal_rank(["a", "b", "c"], {"z"}) == 0
    assert reciprocal_rank([], {"a"}) == 0


def test_averages_over_questions() -> None:
    ranks = [1, 0.5, 0, 0.25]
    assert hit_rate(ranks) == pytest.approx(0.75)
    assert mean_reciprocal_rank(ranks) == pytest.approx(0.4375)


def test_no_questions_is_an_error_not_a_perfect_score() -> None:
    with pytest.raises(ValueError, match="no questions"):
        hit_rate([])
    with pytest.raises(ValueError, match="no questions"):
        mean_reciprocal_rank([])
