"""Tracing: every step is a span of one trace, and no personal data is in it."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import main
from support_agent import llm, observability
from support_agent.agent import tools
from support_agent.observability import span
from support_agent.retrieval.search import search
from tests.conftest import LlmStub, make_chunk
from tests.test_loop import calls, tool_call
from tests.test_pipeline import play, route
from tests.test_search import Steps


class Traces:
    """Finished spans, kept in memory instead of being sent."""

    def __init__(self) -> None:
        self._exporter = InMemorySpanExporter()
        self.client = Langfuse(
            public_key=f"pk-test-{uuid4()}",
            secret_key="sk-test",
            base_url="https://example.invalid",
            mask=observability.mask,
            span_exporter=self._exporter,
            tracer_provider=TracerProvider(),
        )

    def spans(self) -> list[Any]:
        self.client.flush()
        return list(self._exporter.get_finished_spans())

    def names(self) -> list[str]:
        return [item.name for item in self.spans()]

    def parent_of(self, name: str) -> str | None:
        spans = self.spans()
        child = next(item for item in spans if item.name == name)
        if child.parent is None:
            return None
        return next(s.name for s in spans if s.context.span_id == child.parent.span_id)

    def everything(self) -> str:
        """All that would leave this computer, as text."""
        return json.dumps([json.loads(item.to_json()) for item in self.spans()])


@pytest.fixture
def traces(monkeypatch: pytest.MonkeyPatch) -> Iterator[Traces]:
    collected = Traces()
    monkeypatch.setattr(observability, "get_client", lambda: collected.client)
    yield collected
    collected.client.shutdown()


def test_without_keys_there_is_no_client() -> None:
    assert observability.get_client() is None
    with span("step", input="x") as step:
        step.update(output="y")


def test_steps_are_nested(traces: Traces) -> None:
    with span("outer"), span("inner"):
        pass
    assert traces.parent_of("inner") == "outer"
    assert traces.parent_of("outer") is None


def test_text_is_redacted_at_any_depth(traces: Traces) -> None:
    secret = "Mail jane@example.com or call 212-555-0143"
    with span("step", input={"messages": [{"content": secret}]}, metadata={"note": secret}) as step:
        step.update(output=[secret, {"card": "4111 1111 1111 1111"}])
    sent = traces.everything()
    assert "[email]" in sent
    assert "[card]" in sent
    for private in ("jane@example.com", "212-555-0143", "4111"):
        assert private not in sent


def test_an_unknown_object_is_redacted_too(traces: Traces) -> None:
    class Customer:
        def __repr__(self) -> str:
            return "Customer(jane@example.com)"

    with span("step", input=Customer()):
        pass
    assert "jane@example.com" not in traces.everything()


def test_an_error_is_marked_but_its_message_stays_here(traces: Traces) -> None:
    with pytest.raises(ValueError, match="jane"), span("step"):
        raise ValueError("no row for jane@example.com at db.internal")
    sent = traces.everything()
    assert "ValueError" in sent
    assert "db.internal" not in sent
    assert "jane" not in sent


def test_an_llm_call_records_model_tokens_and_cost(traces: Traces, stub: LlmStub) -> None:
    stub.queue(stub.reply("Hello", prompt_tokens=1000, completion_tokens=100))
    llm.chat([{"role": "user", "content": "Hi"}], feature="rewrite")
    (generation,) = traces.spans()
    sent = json.dumps(dict(generation.attributes))
    assert generation.name == "rewrite"
    assert "gpt-4o-mini" in sent
    assert "1000" in sent
    assert "0.00021" in sent


@pytest.mark.usefixtures("shop", "fake_embeddings", "empty_cache")
def test_a_whole_turn_is_one_trace(
    traces: Traces, stub: LlmStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "search", lambda *_args, **_kwargs: [make_chunk(1)])
    stub.queue(
        route(),
        calls(tool_call("search_help_center", query="returns")),
        stub.stream(["30 days [1]."]),
    )
    play("How long can I return a sweater? I'm jane@example.com")
    assert sorted(traces.names()) == sorted(
        ["chat_turn", "cache", "cache", "router", "agent", "search_help_center", "agent"]
    )
    assert len({item.context.trace_id for item in traces.spans()}) == 1
    assert traces.parent_of("search_help_center") == "chat_turn"
    assert "jane@example.com" not in traces.everything()


@pytest.mark.usefixtures("shop", "fake_embeddings", "empty_cache")
def test_streaming_over_http_keeps_one_trace(traces: Traces, stub: LlmStub) -> None:
    """The server runs each piece of a stream in another thread, with a fresh context."""
    client = TestClient(main.app)
    client.post("/session", json={"customer_id": 1})
    stub.queue(
        route(intent="order"),
        calls(tool_call("list_my_orders")),
        stub.stream(["You ", "have ", "three."]),
    )
    client.post("/chat", json={"message": "What did I order?"})
    assert traces.parent_of("list_my_orders") == "chat_turn"
    assert len({item.context.trace_id for item in traces.spans()}) == 1


def test_a_search_shows_what_each_step_found(
    traces: Traces, monkeypatch: pytest.MonkeyPatch
) -> None:
    Steps(monkeypatch)
    search("returns", mode="hybrid_rerank")
    by_name = {item.name: json.dumps(dict(item.attributes)) for item in traces.spans()}
    assert set(by_name) == {"retrieve", "rerank"}
    # Found by both searches, so fusion puts it first.
    assert "doc-14#Section (0.027)" in by_name["retrieve"]
    assert "(5.000)" in by_name["rerank"]


@pytest.mark.usefixtures("shop", "fake_embeddings", "empty_cache")
def test_a_failed_llm_call_ends_its_span(traces: Traces, stub: LlmStub) -> None:
    stub.queue(route(), RuntimeError("secret-host refused"))
    play("How long can I return a sweater?")
    assert traces.names().count("agent") == 1
    assert "RuntimeError" in traces.everything()
    assert "secret-host" not in traces.everything()
