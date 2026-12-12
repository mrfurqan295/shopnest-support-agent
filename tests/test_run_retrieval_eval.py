"""The eval runner, with search and rewriting replaced by fakes."""

from __future__ import annotations

from typing import Any

import pytest

from evals import run_retrieval_eval as runner
from evals.dataset import RagCase
from support_agent.schemas import RetrievedChunk
from tests.conftest import make_chunk


def _case(case_id: str, expected: list[str], **extra: Any) -> RagCase:
    kind = "follow_up" if "history" in extra else "direct" if expected else "not_covered"
    return RagCase(
        id=case_id,
        kind=kind,
        question=f"question {case_id}",
        expected_sections=expected,
        expected_answer="-",
        **extra,
    )


HISTORY = [{"role": "user", "content": "before"}]
CASES = [
    _case("first", ["doc-1#Section"]),
    _case("second", ["doc-2#Section"], history=HISTORY),
    _case("missing", ["doc-9#Section"]),
    _case("other", []),
]


@pytest.fixture
def queries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def search(query: str, *, mode: str) -> list[RetrievedChunk]:
        seen.append(query)
        return [make_chunk(1, score=3.0), make_chunk(2, score=1.0)]

    monkeypatch.setattr(runner, "search", search)
    monkeypatch.setattr(runner, "rewrite", lambda question, history: f"rewritten {question}")
    return seen


def test_scores_count_only_questions_the_help_center_answers(queries: list[str]) -> None:
    result = runner.run_mode("hybrid_rerank", CASES)
    assert result.questions == 3
    assert result.hit_rate == pytest.approx(2 / 3)
    assert result.mrr == pytest.approx((1 + 0.5 + 0) / 3)
    assert result.by_kind == {"direct": 0.5, "follow_up": 1.0}


def test_misses_and_scores_are_kept_for_inspection(queries: list[str]) -> None:
    result = runner.run_mode("hybrid_rerank", CASES)
    rows = {row.id: row for row in result.rows}
    assert rows["missing"].reciprocal_rank == 0
    assert rows["missing"].found == ["doc-1#Section", "doc-2#Section"]
    assert rows["other"].top_score == 3.0


def test_only_the_rewrite_mode_rewrites_and_only_follow_ups(queries: list[str]) -> None:
    runner.run_mode("hybrid_rerank", CASES)
    assert not any(query.startswith("rewritten") for query in queries)
    queries.clear()
    runner.run_mode("hybrid_rerank_rewrite", CASES)
    assert [q for q in queries if q.startswith("rewritten")] == ["rewritten question second"]
