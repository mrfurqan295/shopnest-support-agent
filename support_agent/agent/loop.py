"""The agent loop: the model asks for tools until it has enough to answer.

Each step is one LLM call. Its text is streamed as it arrives, because nobody
knows beforehand whether a step is the final answer.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from dataclasses import dataclass, field

from support_agent import actions, llm
from support_agent.agent.tools import ToolContext, definitions, run_tool, status_text
from support_agent.config import get_settings
from support_agent.observability import span
from support_agent.prompts import render_prompt
from support_agent.schemas import (
    AgentEvent,
    AssistantTurn,
    Citation,
    PendingAction,
    RetrievedChunk,
    TicketPayload,
)

MAX_ANSWER_TOKENS = 500

STEP_LIMIT_TEXT = (
    "I'm sorry, I couldn't work this out. I can pass your question to our support team: "
    "press Confirm below and they will take over."
)
EMPTY_REPLY_TEXT = "I'm sorry, I didn't get that. Could you say it in other words?"

_CITED = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class ToolStep:
    """One tool call and what came back, kept for the evals."""

    name: str
    arguments: str
    result: str


@dataclass
class TurnResult:
    """What the turn came to, for the history, the answer cache and the evals."""

    text: str
    citations: list[Citation] = field(default_factory=list)
    pending: list[PendingAction] = field(default_factory=list)
    steps: list[ToolStep] = field(default_factory=list)
    # False for a refused message, so it can't influence later turns.
    remember: bool = True


def run_turn(message: str, context: ToolContext) -> Generator[AgentEvent, None, TurnResult]:
    """Answer one customer message. Yields events and returns the finished turn."""
    system = render_prompt("agent", today=context.today.isoformat())
    messages: list[llm.Message] = [
        {"role": "system", "content": system},
        *context.history,
        {"role": "user", "content": message},
    ]
    text = ""
    pending: list[PendingAction] = []
    steps: list[ToolStep] = []

    for _ in range(get_settings().max_agent_steps):
        turn = yield from _think(messages, separator="\n\n" if text else "")
        if turn.text:
            text += ("\n\n" if text else "") + turn.text
        if not turn.tool_calls:
            if not text:
                text = EMPTY_REPLY_TEXT
                yield _token(text)
            citations = cited_sources(text, context.sources)
            for citation in citations:
                yield AgentEvent(type="citation", data=citation.model_dump())
            return TurnResult(text, citations, pending, steps)

        messages.append(turn.to_message())
        for call in turn.tool_calls:
            yield AgentEvent(type="status", data={"text": status_text(call.name)})
            with span(call.name, kind="tool", input=call.arguments) as step:
                result = run_tool(call, context)
                step.update(output=result.content)
            steps.append(ToolStep(call.name, call.arguments, result.content))
            # Every call needs an answer with its id, or the API rejects the next request.
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result.content})
            if result.pending:
                pending.append(result.pending)
                yield _pending(result.pending)

    ticket = actions.propose(
        TicketPayload(reason="step_limit", summary=f"The assistant couldn't answer: {message}"),
        customer_id=context.customer_id,
    )
    yield _token(("\n\n" if text else "") + STEP_LIMIT_TEXT)
    yield _pending(ticket)
    return TurnResult(STEP_LIMIT_TEXT, pending=[*pending, ticket], steps=steps)


def _think(
    messages: list[llm.Message], *, separator: str
) -> Generator[AgentEvent, None, AssistantTurn]:
    """One LLM call, passing its text on as token events."""
    stream = llm.stream_chat(
        messages,
        feature="agent",
        tools=definitions(),
        temperature=0.2,
        max_tokens=MAX_ANSWER_TOKENS,
    )
    while True:
        try:
            piece = next(stream)
        except StopIteration as finished:
            return finished.value
        yield _token(separator + piece)
        separator = ""


def cited_sources(text: str, sources: list[RetrievedChunk]) -> list[Citation]:
    """The sources whose numbers appear in `text`. Made-up numbers are ignored."""
    numbers = {int(n) for group in _CITED.findall(text) for n in group.split(",")}
    return [
        Citation(
            number=number,
            # A chunk's first line is "page title > section title".
            title=source.text.split("\n", 1)[0],
            url=source.url,
            text=source.text.partition("\n")[2].strip(),
        )
        for number, source in enumerate(sources, start=1)
        if number in numbers
    ]


def _token(text: str) -> AgentEvent:
    return AgentEvent(type="token", data={"text": text})


def _pending(action: PendingAction) -> AgentEvent:
    return AgentEvent(type="pending_action", data=action.model_dump(mode="json"))
