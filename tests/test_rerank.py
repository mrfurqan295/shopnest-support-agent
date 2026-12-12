"""The reranker reorders candidates by its own score."""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from support_agent.retrieval import rerank
from tests.conftest import make_chunk


class FakeCrossEncoder:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.seen: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, documents: Iterable[str]) -> list[float]:
        self.seen.append((query, list(documents)))
        return self.scores


def test_candidates_are_reordered_and_cut_to_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeCrossEncoder([-3.0, 5.5, 1.2])
    monkeypatch.setattr(rerank, "get_model", lambda: model)
    chunks = [make_chunk(1), make_chunk(2), make_chunk(3)]

    result = rerank.rerank("How long do I have?", chunks, top_k=2)

    assert [(chunk.id, chunk.score) for chunk in result] == [(2, 5.5), (3, 1.2)]
    assert model.seen == [("How long do I have?", [chunk.text for chunk in chunks])]


def test_no_candidates_means_no_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> None:
        raise AssertionError("the model should not be loaded")

    monkeypatch.setattr(rerank, "get_model", fail)
    assert rerank.rerank("anything", [], top_k=4) == []
