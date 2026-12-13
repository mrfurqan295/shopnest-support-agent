"""The same agent built with Pydantic AI, to compare with support_agent/agent/loop.py.

Prompt, tools, business rules and confirmations are shared. Only the loop is the
framework's. `run_turn` has the same signature, so the evals can play both.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache, partial
from typing import Any

# Otherwise the library prints a banner and asks its server for newer versions.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from pydantic_ai import Agent, RunContext, Tool, UsageLimitExceeded, UsageLimits  # noqa: E402
from pydantic_ai.messages import (  # noqa: E402
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    UserPromptPart,
)
from pydantic_ai.models import Model, StreamedResponse  # noqa: E402
from pydantic_ai.models.openai import OpenAIChatModel  # noqa: E402
from pydantic_ai.models.wrapper import WrapperModel  # noqa: E402
from pydantic_ai.providers.openai import OpenAIProvider  # noqa: E402

from support_agent import actions, llm  # noqa: E402
from support_agent.agent.loop import (  # noqa: E402
    EMPTY_REPLY_TEXT,
    MAX_ANSWER_TOKENS,
    STEP_LIMIT_TEXT,
    ToolStep,
    TurnResult,
    cited_sources,
)
from support_agent.agent.tools import TOOLS, ToolContext, run_tool  # noqa: E402
from support_agent.config import get_settings  # noqa: E402
from support_agent.observability import end_generation, span, start_generation  # noqa: E402
from support_agent.prompts import render_prompt  # noqa: E402
from support_agent.schemas import (  # noqa: E402
    AgentEvent,
    PendingAction,
    TicketPayload,
    ToolCall,
    Usage,
)

FEATURE = "agent_framework"


@dataclass
class Turn:
    """What the tools and the stream collect during one customer message."""

    context: ToolContext
    emit: Callable[[AgentEvent], None]
    text: str = ""
    pending: list[PendingAction] = field(default_factory=list)
    steps: list[ToolStep] = field(default_factory=list)

    def say(self, text: str) -> None:
        self.text += text
        self.emit(AgentEvent(type="token", data={"text": text}))

    def offer(self, action: PendingAction) -> None:
        self.pending.append(action)
        self.emit(AgentEvent(type="pending_action", data=action.model_dump(mode="json")))


def run_turn(message: str, context: ToolContext) -> Generator[AgentEvent, None, TurnResult]:
    """Answer one customer message. Yields events and returns the finished turn."""
    events: queue.SimpleQueue[AgentEvent | None] = queue.SimpleQueue()
    turn = Turn(context, events.put)
    # The framework is async and the pipeline is not, so the run gets its own thread.
    run = asyncio.run_coroutine_threadsafe(_answer(message, turn), _event_loop())
    run.add_done_callback(lambda _: events.put(None))
    try:
        while (event := events.get()) is not None:
            yield event
    finally:
        run.cancel()

    try:
        run.result()
    except UsageLimitExceeded:
        turn.say(("\n\n" if turn.text else "") + STEP_LIMIT_TEXT)
        summary = f"The assistant couldn't answer: {message}"
        ticket = TicketPayload(reason="step_limit", summary=summary)
        turn.offer(actions.propose(ticket, customer_id=context.customer_id))
        turn.text = STEP_LIMIT_TEXT
    if not turn.text:
        turn.say(EMPTY_REPLY_TEXT)
    citations = cited_sources(turn.text, context.sources)
    while not events.empty():
        if (event := events.get()) is not None:
            yield event
    for citation in citations:
        yield AgentEvent(type="citation", data=citation.model_dump())
    return TurnResult(turn.text, citations, turn.pending, turn.steps)


async def _answer(message: str, turn: Turn) -> None:
    await _agent().run(
        message,
        deps=turn,
        model=_model(),
        message_history=_history(turn.context.history),
        usage_limits=UsageLimits(request_limit=get_settings().max_agent_steps),
        event_stream_handler=_stream_text,
    )


@cache
def _agent() -> Agent[Turn, str]:
    return Agent(
        deps_type=Turn,
        instructions=_instructions,
        tools=[
            Tool.from_schema(
                partial(_call_tool, tool.name),
                name=tool.name,
                description=tool.description,
                json_schema=tool.args.model_json_schema(),
                takes_ctx=True,
                # Two searches at once would mix up the source numbers.
                sequential=True,
            )
            for tool in TOOLS.values()
        ],
        model_settings={"temperature": 0.2, "max_tokens": MAX_ANSWER_TOKENS},
    )


def _instructions(ctx: RunContext[Turn]) -> str:
    return render_prompt("agent", today=ctx.deps.context.today.isoformat())


def _call_tool(name: str, ctx: RunContext[Turn], **arguments: Any) -> str:
    turn = ctx.deps
    turn.emit(AgentEvent(type="status", data={"text": TOOLS[name].status}))
    call = ToolCall(id=ctx.tool_call_id or "", name=name, arguments=json.dumps(arguments))
    with span(name, kind="tool", input=call.arguments) as step:
        result = run_tool(call, turn.context)
        step.update(output=result.content)
    turn.steps.append(ToolStep(name, call.arguments, result.content))
    if result.pending:
        turn.offer(result.pending)
    return result.content


async def _stream_text(ctx: RunContext[Turn], events: AsyncIterable[Any]) -> None:
    separator = "\n\n" if ctx.deps.text else ""
    async for event in events:
        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
            piece = event.part.content
        elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
            piece = event.delta.content_delta
        else:
            continue
        if piece:
            ctx.deps.say(separator + piece)
            separator = ""


def _history(messages: list[llm.Message]) -> list[ModelMessage]:
    return [
        ModelRequest([UserPromptPart(message["content"])])
        if message["role"] == "user"
        else ModelResponse([TextPart(message["content"])])
        for message in messages
    ]


class MeteredModel(WrapperModel):
    """Adds the budget check, the usage log and the trace that llm.py gives every call."""

    @asynccontextmanager
    async def request_stream(
        self, messages: list[ModelMessage], *args: Any, **kwargs: Any
    ) -> AsyncGenerator[StreamedResponse]:
        llm.check_budget()
        started = time.perf_counter()
        sent = ModelMessagesTypeAdapter.dump_python(messages, mode="json")
        step = start_generation(FEATURE, model=self.model_name, messages=sent)
        async with self.wrapped.request_stream(messages, *args, **kwargs) as response:
            yield response
        tokens = response.usage
        usage = Usage(
            timestamp=datetime.now(UTC),
            feature=FEATURE,
            model=self.model_name,
            prompt_tokens=tokens.input_tokens,
            completion_tokens=tokens.output_tokens,
            latency_ms=round((time.perf_counter() - started) * 1000),
            cost_usd=llm.cost_usd(self.model_name, tokens.input_tokens, tokens.output_tokens),
        )
        llm.log_usage(usage)
        end_generation(step, usage, str(response.get().parts))


@cache
def _model() -> Model:
    settings = get_settings()
    key = settings.llm_api_key.get_secret_value()
    provider = OpenAIProvider(base_url=settings.llm_base_url, api_key=key)
    return MeteredModel(OpenAIChatModel(settings.llm_model, provider=provider))


@cache
def _event_loop() -> asyncio.AbstractEventLoop:
    """One loop for all turns, so the connection to the API stays open between them."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop
