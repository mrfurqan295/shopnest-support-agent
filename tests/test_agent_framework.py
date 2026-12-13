"""The Pydantic AI agent with a fake model. It has to behave like the hand-written loop."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from agent_framework import agent
from data.seed.generate_data import Dataset
from support_agent import db, llm, usage
from support_agent.agent import loop, tools
from support_agent.agent.loop import TurnResult
from support_agent.agent.tools import ToolContext
from support_agent.config import get_settings
from support_agent.schemas import AgentEvent
from tests.conftest import SEED_DATE, make_chunk

Step = list[str] | dict[str, Any]


class FakeModel:
    """Plays queued steps: a list of text pieces, or tool names with their arguments."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.requests: list[list[ModelMessage]] = []
        self.info: AgentInfo | None = None

    async def stream(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        self.requests.append(messages)
        self.info = info
        step = self.steps.pop(0)
        if isinstance(step, list):
            for piece in step:
                yield piece
            return
        for index, (name, arguments) in enumerate(step.items()):
            call = DeltaToolCall(name, json.dumps(arguments), tool_call_id=f"call_{index}")
            yield {index: call}


@pytest.fixture
def play(monkeypatch: pytest.MonkeyPatch) -> Any:
    def run(
        fake: FakeModel, message: str = "Hi", customer_id: int = 1, history: list | None = None
    ) -> tuple[list[AgentEvent], TurnResult]:
        model = agent.MeteredModel(FunctionModel(stream_function=fake.stream))
        monkeypatch.setattr(agent, "_model", lambda: model)
        context = ToolContext(customer_id=customer_id, today=SEED_DATE, history=history or [])
        turn = agent.run_turn(message, context)
        events = []
        while True:
            try:
                events.append(next(turn))
            except StopIteration as stop:
                return events, stop.value

    return run


@pytest.fixture
def help_center(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [make_chunk(1), make_chunk(2)]
    monkeypatch.setattr(tools, "search", lambda *_args, **_kwargs: chunks)


def of_type(events: list[AgentEvent], kind: str) -> list[dict[str, Any]]:
    return [event.data for event in events if event.type == kind]


def test_text_is_streamed_in_pieces(play: Any) -> None:
    events, result = play(FakeModel(["Hel", "lo!"]))
    assert [data["text"] for data in of_type(events, "token")] == ["Hel", "lo!"]
    assert result.text == "Hello!"


def test_a_tool_result_reaches_the_model_and_its_source_is_cited(
    play: Any, help_center: None
) -> None:
    fake = FakeModel({"search_help_center": {"query": "returns"}}, ["30 days [2]."])
    events, result = play(fake)
    assert of_type(events, "status") == [{"text": "Searching the help center…"}]
    last = fake.requests[1][-1]
    assert isinstance(last, ModelRequest)
    (part,) = [part for part in last.parts if isinstance(part, ToolReturnPart)]
    assert "text of chunk 1" in str(part.content)
    assert [c.number for c in result.citations] == [2]
    assert of_type(events, "citation")[0]["number"] == 2
    assert [(step.name, json.loads(step.arguments)) for step in result.steps] == [
        ("search_help_center", {"query": "returns"})
    ]


def test_wrong_arguments_go_back_to_the_model(play: Any) -> None:
    fake = FakeModel({"get_order_status": {"order_id": "none"}}, ["Which order?"])
    _, result = play(fake)
    assert "Invalid arguments" in result.steps[0].result
    assert result.text == "Which order?"


def test_the_model_gets_the_shared_prompt_tools_and_history(play: Any) -> None:
    fake = FakeModel(["Fine."])
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    play(fake, "How are you?", history=history)
    assert fake.info is not None
    assert len(fake.info.function_tools) == len(tools.TOOLS)
    assert "2026-12-12" in (fake.info.instructions or "")
    assert fake.info.model_settings and fake.info.model_settings["max_tokens"] <= 800
    said = [part.content for message in fake.requests[0] for part in message.parts]
    assert said == ["Hi", "Hello", "How are you?"]


def test_a_refund_only_becomes_a_pending_action(play: Any, shop: Dataset) -> None:
    order_id = shop.edge_cases["window_last_day"]
    arguments = {"order_id": order_id, "items": [], "reason": "Too small"}
    events, result = play(FakeModel({"create_refund_request": arguments}, ["Press Confirm."]))
    (action,) = of_type(events, "pending_action")
    assert [str(pending.id) for pending in result.pending] == [action["id"]]
    assert db.fetch_all("SELECT 1 FROM refunds WHERE order_id = %s", (order_id,)) == []


def test_the_step_limit_hands_over_to_a_human(
    play: Any, shop: Dataset, help_center: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_AGENT_STEPS", "3")
    get_settings.cache_clear()
    fake = FakeModel(*({"search_help_center": {"query": "again"}} for _ in range(4)))
    events, result = play(fake)
    assert len(fake.requests) == 3
    assert result.text == loop.STEP_LIMIT_TEXT
    assert [action["kind"] for action in of_type(events, "pending_action")] == ["ticket"]


def test_every_call_is_logged_and_the_budget_stops_it(
    play: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    play(FakeModel(["Hi"]))
    assert [row.feature for row in usage.load_usage()] == ["agent_framework"]
    monkeypatch.setenv("BUDGET_LIMIT_USD", "0")
    get_settings.cache_clear()
    with pytest.raises(llm.BudgetExceededError):
        play(FakeModel(["Hi"]))
