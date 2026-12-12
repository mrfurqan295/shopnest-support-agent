"""Each retrieval mode runs exactly its own steps, so the ablation compares like with like."""

from __future__ import annotations

from typing import Any

import pytest

from support_agent.config import get_settings
from support_agent.retrieval import search as search_module
from support_agent.retrieval.search import search
from tests.conftest import make_chunk

HISTORY = [{"role": "user", "content": "Can I return a sweater?"}]


class Steps:
    """Replaces every step with a fake that records how it was called."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ran: list[str] = []
        self.args: dict[str, Any] = {}

        def vector(query: str, *, limit: int, category: str | None = None) -> list:
            self._record("vector", query=query, limit=limit, category=category)
            return [make_chunk(n) for n in range(1, 31)][:limit]

        def keyword(query: str, *, limit: int, category: str | None = None) -> list:
            self._record("keyword", query=query, limit=limit, category=category)
            return [make_chunk(n) for n in range(30, 0, -1)][:limit]

        def rerank(query: str, chunks: list, *, top_k: int) -> list:
            self._record("rerank", query=query, count=len(chunks))
            scores = [5.0, 1.0, -2.0, -9.0]
            return [c.model_copy(update={"score": s}) for c, s in zip(chunks, scores, strict=False)]

        def rewrite(question: str, history: list) -> str:
            self._record("rewrite", history=history)
            return f"rewritten: {question}"

        monkeypatch.setattr(search_module.vector, "search", vector)
        monkeypatch.setattr(search_module.keyword, "search", keyword)
        monkeypatch.setattr(search_module, "rerank", rerank)
        monkeypatch.setattr(search_module, "rewrite", rewrite)

    def _record(self, step: str, **args: Any) -> None:
        self.ran.append(step)
        self.args[step] = args


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> Steps:
    monkeypatch.setenv("MIN_RERANK_SCORE", "-100")
    get_settings.cache_clear()
    return Steps(monkeypatch)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("vector", ["vector"]),
        ("keyword", ["keyword"]),
        ("hybrid", ["vector", "keyword"]),
        ("hybrid_rerank", ["vector", "keyword", "rerank"]),
        ("hybrid_rerank_rewrite", ["rewrite", "vector", "keyword", "rerank"]),
    ],
)
def test_each_mode_runs_its_own_steps(steps: Steps, mode: str, expected: list[str]) -> None:
    result = search("What about shoes?", mode=mode, history=HISTORY)
    assert steps.ran == expected
    assert len(result) == 4


def test_the_default_mode_comes_from_the_settings(steps: Steps) -> None:
    search("What about shoes?", history=HISTORY)
    assert steps.ran[0] == "rewrite"


def test_the_rewritten_query_is_used_everywhere(steps: Steps) -> None:
    search("What about shoes?", mode="hybrid_rerank_rewrite", history=HISTORY)
    for step in ("vector", "keyword", "rerank"):
        assert steps.args[step]["query"] == "rewritten: What about shoes?"


def test_fusion_gets_more_candidates_than_the_reranker_reads(steps: Steps) -> None:
    search("shoes", mode="hybrid_rerank")
    assert steps.args["vector"]["limit"] == 20
    assert steps.args["rerank"]["count"] == 10


def test_the_category_filter_reaches_both_searches(steps: Steps) -> None:
    search("shoes", mode="hybrid", category="returns")
    assert steps.args["vector"]["category"] == "returns"
    assert steps.args["keyword"]["category"] == "returns"


def test_chunks_below_the_minimum_rerank_score_are_dropped(
    steps: Steps, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MIN_RERANK_SCORE", "-3")
    get_settings.cache_clear()
    assert [chunk.score for chunk in search("shoes", mode="hybrid_rerank")] == [5.0, 1.0, -2.0]


def test_a_correct_but_low_score_is_kept_by_default(
    steps: Steps, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lowest correct answer in the eval scored -11.3."""
    monkeypatch.delenv("MIN_RERANK_SCORE")
    get_settings.cache_clear()
    assert len(search("shoes", mode="hybrid_rerank")) == 4


def test_a_blank_query_finds_nothing(steps: Steps) -> None:
    assert search("   ") == []
    assert steps.ran == []
