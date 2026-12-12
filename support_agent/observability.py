"""Traces every step of a chat turn in Langfuse, without personal data.

Tracing is off until LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set. All
text goes through `mask` first, because a trace leaves this computer.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any

from langfuse import Langfuse

from support_agent.config import get_settings
from support_agent.guardrails.pii import redact
from support_agent.schemas import Usage


@cache
def get_client() -> Langfuse | None:
    settings = get_settings()
    secret_key = settings.langfuse_secret_key.get_secret_value()
    if not settings.langfuse_public_key or not secret_key:
        return None
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=secret_key,
        base_url=settings.langfuse_host,
        mask=mask,
    )


def flush() -> None:
    """Send what is still waiting. Needed before a short script or the server ends."""
    if client := get_client():
        client.flush()


def mask(*, data: Any, **_: Any) -> Any:
    """Redact every string in `data`. Unknown objects become redacted text."""
    if data is None or isinstance(data, bool | int | float):
        return data
    if isinstance(data, dict):
        return {str(key): mask(data=value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return [mask(data=value) for value in data]
    return redact(str(data))


class Step:
    """One step of a trace. Does nothing when tracing is off."""

    def __init__(self, observation: Any = None) -> None:
        self._observation = observation

    def update(self, **fields: Any) -> None:
        if self._observation is not None:
            self._observation.update(**fields)

    def fail(self, error: BaseException) -> None:
        """Mark the step as failed. Only the type: messages can hold hosts or customer data."""
        self.update(level="ERROR", status_message=type(error).__name__)

    def end(self) -> None:
        if self._observation is not None:
            self._observation.end()


@contextmanager
def span(name: str, *, kind: str = "span", **fields: Any) -> Iterator[Step]:
    """A step that contains everything traced inside the `with` block."""
    client = get_client()
    if client is None:
        yield Step()
        return
    error: Exception | None = None
    with client.start_as_current_observation(name=name, as_type=kind, **fields) as observation:
        step = Step(observation)
        try:
            yield step
        except Exception as exc:
            # Caught here, because the library would record the full message.
            step.fail(exc)
            error = exc
    if error is not None:
        raise error


def start_generation(feature: str, *, model: str, messages: Any) -> Step:
    """An LLM call. The caller ends it, because a streamed call outlives its function."""
    client = get_client()
    if client is None:
        return Step()
    return Step(
        client.start_observation(name=feature, as_type="generation", model=model, input=messages)
    )


def end_generation(step: Step, usage: Usage, output: Any) -> None:
    step.update(
        output=output,
        usage_details={"input": usage.prompt_tokens, "output": usage.completion_tokens},
        cost_details={"total": usage.cost_usd},
    )
    step.end()
