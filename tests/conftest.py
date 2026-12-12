"""Shared fixtures. Unit tests never touch the network: LlmStub replaces the client."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from support_agent import config, llm
from support_agent.schemas import RetrievedChunk


class _TimeWithoutSleeping:
    """The real time module with sleep removed, so retry backoff is instant."""

    @staticmethod
    def sleep(_seconds: float) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A throwaway data dir and known settings; the developer's .env is never read."""
    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    for name in config.Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LLM_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("BUDGET_WARN_USD", "1.50")
    monkeypatch.setenv("BUDGET_LIMIT_USD", "2.00")

    config.get_settings.cache_clear()
    llm.get_client.cache_clear()
    llm._REJECTED_PARAMS.clear()
    llm._WARNED_UNPRICED.clear()
    monkeypatch.setattr(llm, "time", _TimeWithoutSleeping())
    yield
    config.get_settings.cache_clear()


class LlmStub:
    """Stands in for openai.OpenAI: returns queued replies and records the calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[dict[str, Any]] = []
        self._replies: list[Any] = []
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self._create))
        )
        monkeypatch.setattr(llm, "get_client", lambda: client)

    def queue(self, *replies: Any) -> LlmStub:
        """Queue replies. An Exception in the queue is raised instead."""
        self._replies.extend(replies)
        return self

    def _create(self, **params: Any) -> Any:
        # Copy the messages: callers append to the same list between calls.
        self.calls.append({**params, "messages": list(params["messages"])})
        if not self._replies:
            raise AssertionError("the fake client ran out of queued replies")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    @staticmethod
    def reply(
        content: str,
        *,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
        with_usage: bool = True,
    ) -> SimpleNamespace:
        """A non-streaming response."""
        usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage if with_usage else None,
        )

    @staticmethod
    def stream(
        pieces: list[str] | None = None,
        *,
        tool_pieces: list[tuple[int, str | None, str | None, str | None]] | None = None,
        finish_reason: str = "stop",
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
        with_usage: bool = True,
    ) -> Iterator[SimpleNamespace]:
        """A streamed response, shaped like the real API.

        `tool_pieces` are (index, id, name, arguments) fragments. The API sends
        the id and name once, then the arguments a few characters at a time.
        """

        def chunk(finish: str | None = None, **delta: Any) -> SimpleNamespace:
            fields = {"content": None, "tool_calls": None, **delta}
            choice = SimpleNamespace(delta=SimpleNamespace(**fields), finish_reason=finish)
            return SimpleNamespace(choices=[choice], usage=None)

        for piece in pieces or []:
            yield chunk(content=piece)
        for index, call_id, name, arguments in tool_pieces or []:
            function = SimpleNamespace(name=name, arguments=arguments)
            yield chunk(tool_calls=[SimpleNamespace(index=index, id=call_id, function=function)])
        yield chunk(finish=finish_reason)
        if with_usage:
            usage = SimpleNamespace(
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
            )
            yield SimpleNamespace(choices=[], usage=usage)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> LlmStub:
    return LlmStub(monkeypatch)


def make_chunk(chunk_id: int, *, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        doc=f"doc-{chunk_id}",
        section_title="Section",
        category="returns",
        url=f"/help/doc-{chunk_id}",
        text=f"text of chunk {chunk_id}",
        score=score,
    )
