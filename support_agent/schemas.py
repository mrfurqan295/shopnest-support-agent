"""Pydantic models for data that moves between modules."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class Usage(BaseModel):
    """Tokens, time and money for one LLM call. One line in the usage log."""

    timestamp: datetime
    # Which part of the app made the call: "router", "agent", "rewrite", ...
    feature: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float
    # True when the provider sent no usage block and tokens are len(text) / 4.
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ToolCall(BaseModel):
    """A function the model asked for. It is a request: our code decides whether to run it."""

    id: str
    name: str
    # JSON text exactly as the model wrote it. May be invalid or cut off.
    arguments: str


class AssistantTurn(BaseModel):
    """One complete model reply: text, tool calls, or both."""

    text: str
    tool_calls: list[ToolCall]
    # "stop", "tool_calls", or "length" when max_tokens cut the reply short.
    finish_reason: str | None
    usage: Usage

    def to_message(self) -> dict[str, Any]:
        """This turn as a chat message, to append to the history."""
        message: dict[str, Any] = {"role": "assistant", "content": self.text or None}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message


class Section(BaseModel):
    """One headed part of a help page."""

    doc: str
    doc_title: str
    title: str
    category: str
    url: str
    text: str

    @property
    def key(self) -> str:
        """The name the eval files use for this section."""
        return f"{self.doc}#{self.title}"


class Chunk(BaseModel):
    """A piece of one section, small enough for the embedding model to read whole."""

    doc: str
    section_title: str
    category: str
    url: str
    # Order within the document.
    position: int
    # Starts with "page title > section title", which helps both kinds of search.
    text: str


class RetrievedChunk(BaseModel):
    """A chunk found by a search. `score` is only comparable within one search step."""

    id: int
    doc: str
    section_title: str
    category: str
    url: str
    text: str
    score: float

    @property
    def key(self) -> str:
        return f"{self.doc}#{self.section_title}"
