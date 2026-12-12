"""Retrieval metrics in plain Python."""

from __future__ import annotations

from collections.abc import Collection, Sequence


def reciprocal_rank(found: Sequence[str], expected: Collection[str]) -> float:
    """1 / position of the first expected section, or 0 if none was found."""
    for position, key in enumerate(found, start=1):
        if key in expected:
            return 1 / position
    return 0.0


def hit_rate(reciprocal_ranks: Sequence[float]) -> float:
    """Share of questions with at least one expected section in the results."""
    _require_questions(reciprocal_ranks)
    return sum(rank > 0 for rank in reciprocal_ranks) / len(reciprocal_ranks)


def mean_reciprocal_rank(reciprocal_ranks: Sequence[float]) -> float:
    """Like hit rate, but a first place counts more than a fourth."""
    _require_questions(reciprocal_ranks)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def _require_questions(values: Sequence[float]) -> None:
    if not values:
        raise ValueError("no questions to score")
