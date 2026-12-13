"""The LLM judge, with a fake LLM. Its calls must go through llm.py."""

from __future__ import annotations

import json
from typing import Any

import pytest

from evals.judge import grade
from support_agent import llm, usage
from support_agent.config import get_settings
from tests.conftest import LlmStub


def replies(*payloads: dict) -> list[Any]:
    return [LlmStub.reply(json.dumps(payload)) for payload in payloads]


CORRECT = {"understood": "They have 30 days.", "conflict": False, "missing": False}


def test_an_answer_with_sources_gets_three_scores(stub: LlmStub) -> None:
    stub.queue(
        *replies(
            CORRECT,
            {"truths": ["30 days"]},
            {"claims": ["30 days", "free"]},
            {"verdicts": [{"verdict": "yes"}, {"verdict": "no", "reason": "Not free."}]},
            {"statements": ["30 days", "free"]},
            {"verdicts": [{"verdict": "yes"}, {"verdict": "yes"}]},
        )
    )
    grades = grade("How long?", "30 days, free.", expected="30 days.", sources=["30 days."])
    assert grades.correct
    assert "They have 30 days." in grades.reason
    assert grades.faithfulness == 0.5
    assert grades.relevancy == 1.0


@pytest.mark.parametrize("problem", ["conflict", "missing"])
def test_one_problem_is_enough_for_a_wrong_answer(stub: LlmStub, problem: str) -> None:
    stub.queue(*replies(CORRECT | {problem: True}))
    grades = grade("How long?", "15 days.", expected="30 days.", sources=[])
    assert not grades.correct
    assert grades.reason.startswith(problem)


def test_every_judge_call_is_logged_as_judge(stub: LlmStub) -> None:
    stub.queue(*replies(CORRECT))
    grades = grade("Hi?", "I don't know.", expected="Not covered.", sources=[])
    assert grades.faithfulness is None
    assert [row.feature for row in usage.load_usage()] == ["judge"]


def test_the_budget_limit_stops_the_judge(stub: LlmStub, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUDGET_LIMIT_USD", "0")
    get_settings.cache_clear()
    with pytest.raises(llm.BudgetExceededError):
        grade("Hi?", "Hello.", expected="Hello.", sources=[])
