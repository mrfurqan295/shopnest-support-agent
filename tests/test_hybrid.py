"""Reciprocal Rank Fusion merges rankings whose scores can't be compared."""

from __future__ import annotations

import pytest

from support_agent.retrieval.hybrid import fuse
from tests.conftest import make_chunk


def _ids(*ids: int) -> list:
    return [make_chunk(chunk_id) for chunk_id in ids]


def test_a_chunk_in_both_lists_beats_the_top_of_one_list() -> None:
    fused = fuse([_ids(1, 2, 3), _ids(4, 2, 5)])
    assert fused[0].id == 2


def test_the_score_is_the_sum_of_one_over_sixty_plus_rank() -> None:
    fused = fuse([_ids(1, 2), _ids(2)])
    scores = {chunk.id: chunk.score for chunk in fused}
    assert scores[1] == pytest.approx(1 / 61)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)


def test_the_original_scores_do_not_matter() -> None:
    """Keyword scores can be 100 times larger than cosine similarities."""
    loud = [make_chunk(1, score=900.0), make_chunk(2, score=800.0)]
    quiet = [make_chunk(2, score=0.1), make_chunk(3, score=0.05)]
    assert fuse([loud, quiet])[0].id == 2


def test_each_chunk_appears_once() -> None:
    assert sorted(chunk.id for chunk in fuse([_ids(1, 2), _ids(2, 1)])) == [1, 2]


def test_one_empty_list_keeps_the_order_of_the_other() -> None:
    assert [chunk.id for chunk in fuse([_ids(3, 1, 2), []])] == [3, 1, 2]
    assert fuse([[], []]) == []
