"""Follow-up questions become standalone queries; a failure never blocks the search."""

from __future__ import annotations

import httpx2
import pytest
from openai import AuthenticationError

from support_agent import usage
from support_agent.llm import BudgetExceededError
from support_agent.retrieval.query_rewrite import rewrite
from tests.conftest import LlmStub

HISTORY = [
    {"role": "user", "content": "How long do I have to return a sweater?"},
    {"role": "assistant", "content": "30 days from delivery."},
]


def test_without_history_no_call_is_made(stub: LlmStub) -> None:
    assert rewrite("What about headphones?", []) == "What about headphones?"
    assert stub.calls == []


def test_a_follow_up_is_rewritten_using_the_history(stub: LlmStub) -> None:
    stub.queue(stub.reply("return window for headphones"))

    assert rewrite("What about headphones?", HISTORY) == "return window for headphones"

    (call,) = stub.calls
    system, user = call["messages"]
    assert "search query" in system["content"]
    assert "Customer: How long do I have to return a sweater?" in user["content"]
    assert "Assistant: 30 days from delivery." in user["content"]
    assert user["content"].endswith("Last message: What about headphones?")
    assert call["max_tokens"] <= 100
    assert call["temperature"] == 0
    assert [row.feature for row in usage.load_usage()] == ["rewrite"]


def test_tool_messages_are_left_out_of_the_history(stub: LlmStub) -> None:
    stub.queue(stub.reply("track order 1042"))
    history = [
        *HISTORY,
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "secret order data"},
    ]

    rewrite("And the other one?", history)

    prompt = stub.calls[0]["messages"][1]["content"]
    assert "secret order data" not in prompt
    assert "None" not in prompt


def test_only_the_recent_history_is_sent(stub: LlmStub) -> None:
    stub.queue(stub.reply("query"))
    history = [{"role": "user", "content": f"message {n}."} for n in range(20)]

    rewrite("And this?", history)

    prompt = stub.calls[0]["messages"][1]["content"]
    assert "message 19." in prompt
    assert "message 13." not in prompt


@pytest.mark.parametrize("reply", ["", "   ", "x" * 400])
def test_an_unusable_reply_falls_back_to_the_question(stub: LlmStub, reply: str) -> None:
    stub.queue(stub.reply(reply))
    assert rewrite("What about headphones?", HISTORY) == "What about headphones?"


def test_quotes_and_line_breaks_are_cleaned(stub: LlmStub) -> None:
    stub.queue(stub.reply('"return window\nfor headphones"'))
    assert rewrite("What about headphones?", HISTORY) == "return window for headphones"


def test_a_failed_call_falls_back_to_the_question(stub: LlmStub) -> None:
    request = httpx2.Request("POST", "https://example.invalid/v1/x")
    response = httpx2.Response(401, request=request)
    stub.queue(AuthenticationError("bad key", response=response, body=None))
    assert rewrite("What about headphones?", HISTORY) == "What about headphones?"


def test_the_budget_limit_is_not_hidden(stub: LlmStub, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("support_agent.llm.total_spend_usd", lambda: 99.0)
    with pytest.raises(BudgetExceededError):
        rewrite("What about headphones?", HISTORY)
