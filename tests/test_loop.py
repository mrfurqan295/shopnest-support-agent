"""The agent loop with a fake LLM: think, call a tool, look at the result, answer."""

from __future__ import annotations

import json
from typing import Any

import pytest

from data.seed.generate_data import Dataset
from support_agent import db
from support_agent.agent import loop, tools
from support_agent.agent.loop import TurnResult, run_turn
from support_agent.agent.tools import ToolContext
from support_agent.config import get_settings
from support_agent.schemas import AgentEvent
from tests.conftest import SEED_DATE, LlmStub, make_chunk


def context(customer_id: int = 1, **fields: Any) -> ToolContext:
    return ToolContext(customer_id=customer_id, today=SEED_DATE, **fields)


def tool_call(name: str, *, index: int = 0, **arguments: Any) -> tuple[int, str, str, str]:
    return index, f"call_{index}", name, json.dumps(arguments)


def calls(*parts: tuple[int, str, str, str], text: list[str] | None = None) -> Any:
    return LlmStub.stream(text, tool_pieces=list(parts), finish_reason="tool_calls")


def play(message: str, ctx: ToolContext) -> tuple[list[AgentEvent], TurnResult]:
    """Run a turn to its end and keep both the events and the result."""
    events = []
    turn = run_turn(message, ctx)
    while True:
        try:
            events.append(next(turn))
        except StopIteration as stop:
            return events, stop.value


def of_type(events: list[AgentEvent], kind: str) -> list[dict[str, Any]]:
    return [event.data for event in events if event.type == kind]


def said(events: list[AgentEvent]) -> str:
    return "".join(data["text"] for data in of_type(events, "token"))


@pytest.fixture
def help_center(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [make_chunk(1), make_chunk(2)]
    monkeypatch.setattr(tools, "search", lambda *_args, **_kwargs: chunks)


def test_an_answer_without_tools_is_streamed_in_pieces(stub: LlmStub) -> None:
    stub.queue(stub.stream(["Hel", "lo!"]))
    events, result = play("Hi", context())
    assert [data["text"] for data in of_type(events, "token")] == ["Hel", "lo!"]
    assert result.text == "Hello!"
    assert len(stub.calls) == 1


def test_the_model_sees_the_result_of_its_tool_call(stub: LlmStub, help_center: None) -> None:
    stub.queue(
        calls(tool_call("search_help_center", query="return window")),
        stub.stream(["30 days [1]."]),
    )
    events, result = play("How long do I have?", context())
    assert of_type(events, "status") == [{"text": "Searching the help center…"}]
    assert said(events) == "30 days [1]."

    second = stub.calls[1]["messages"]
    assert [message["role"] for message in second] == ["system", "user", "assistant", "tool"]
    assert second[-1]["tool_call_id"] == "call_0"
    assert "text of chunk 1" in second[-1]["content"]
    assert result.text == "30 days [1]."
    assert [(step.name, step.arguments) for step in result.steps] == [
        ("search_help_center", '{"query": "return window"}')
    ]


def test_two_calls_in_one_step_both_get_an_answer(stub: LlmStub, help_center: None) -> None:
    stub.queue(
        calls(
            tool_call("search_help_center", query="returns"),
            tool_call("search_help_center", index=1, query="shipping"),
        ),
        stub.stream(["Done."]),
    )
    play("Two things", context())
    answered = [m["tool_call_id"] for m in stub.calls[1]["messages"] if m["role"] == "tool"]
    assert answered == ["call_0", "call_1"]


def test_a_failed_call_goes_back_to_the_model(stub: LlmStub, help_center: None) -> None:
    stub.queue(
        calls((0, "call_0", "search_help_center", '{"query": "ret')),
        calls(tool_call("search_help_center", query="returns")),
        stub.stream(["30 days."]),
    )
    events, _ = play("How long?", context())
    assert "JSON" in stub.calls[1]["messages"][-1]["content"]
    assert said(events) == "30 days."


def test_only_cited_sources_are_sent(stub: LlmStub, help_center: None) -> None:
    stub.queue(
        calls(tool_call("search_help_center", query="returns")),
        stub.stream(["Yes [2], and also [2] and [9]."]),
    )
    events, result = play("Can I?", context())
    citations = of_type(events, "citation")
    assert [(c["number"], c["url"]) for c in citations] == [(2, "/help/doc-2")]
    assert [c.number for c in result.citations] == [2]


def test_text_before_and_after_a_tool_call_does_not_run_together(
    stub: LlmStub, help_center: None
) -> None:
    stub.queue(
        calls(tool_call("search_help_center", query="returns"), text=["Let me check."]),
        stub.stream(["It is 30 days."]),
    )
    events, result = play("How long?", context())
    assert said(events) == "Let me check.\n\nIt is 30 days."
    assert result.text == said(events)


def test_the_history_comes_before_the_question(stub: LlmStub) -> None:
    stub.queue(stub.stream(["Fine."]))
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    play("How are you?", context(history=history))
    sent = stub.calls[0]["messages"]
    assert [m["content"] for m in sent[1:]] == ["Hi", "Hello", "How are you?"]
    assert "2026-12-12" in sent[0]["content"]


def test_a_refund_becomes_a_pending_action(stub: LlmStub, shop: Dataset) -> None:
    order_id = shop.edge_cases["window_last_day"]
    stub.queue(
        calls(tool_call("create_refund_request", order_id=order_id, items=[], reason="Too small")),
        stub.stream(["Please press Confirm."]),
    )
    events, result = play("Refund my sweater", context())
    (action,) = of_type(events, "pending_action")
    assert action["kind"] == "refund"
    assert [str(pending.id) for pending in result.pending] == [action["id"]]
    assert db.fetch_all("SELECT 1 FROM refunds WHERE order_id = %s", (order_id,)) == []


def test_the_step_limit_hands_over_to_a_human(
    stub: LlmStub, shop: Dataset, help_center: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_AGENT_STEPS", "3")
    get_settings.cache_clear()
    stub.queue(*(calls(tool_call("search_help_center", query="again")) for _ in range(3)))
    events, result = play("Solve this riddle", context())
    assert len(stub.calls) == 3
    assert said(events) == loop.STEP_LIMIT_TEXT
    (action,) = of_type(events, "pending_action")
    assert action["kind"] == "ticket"
    assert result.text == loop.STEP_LIMIT_TEXT


def test_an_empty_reply_still_tells_the_customer_something(stub: LlmStub) -> None:
    stub.queue(stub.stream([]))
    events, _ = play("Hi", context())
    assert said(events) == loop.EMPTY_REPLY_TEXT


def test_the_model_gets_the_tools_and_an_output_limit(stub: LlmStub) -> None:
    stub.queue(stub.stream(["Hi"]))
    play("Hi", context())
    assert len(stub.calls[0]["tools"]) == len(tools.TOOLS)
    assert stub.calls[0]["max_tokens"] <= 800
