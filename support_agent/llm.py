"""The single door to the LLM.

Every call goes through this module, so usage, cost and the budget guard are
never skipped. It uses only the OpenAI-compatible Chat Completions API, so
switching provider means changing LLM_BASE_URL and nothing else.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable, Generator, Sequence
from datetime import UTC, datetime
from functools import cache
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from support_agent import db
from support_agent.config import REFERENCE_MODEL, get_price, get_settings
from support_agent.observability import Step, end_generation, start_generation
from support_agent.prompts import render_prompt
from support_agent.schemas import AssistantTurn, ToolCall, Usage

logger = logging.getLogger(__name__)

Message = dict[str, Any]

MAX_ATTEMPTS = 3

RETRYABLE_ERRORS = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
)

# Reasoning models reject `temperature` and rename `max_tokens`.
REASONING_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")
# Their hidden thinking counts against the output cap, so without this extra
# room a small cap is used up by thinking and the reply comes back empty.
REASONING_HEADROOM_TOKENS = 1000
REASONING_EFFORT = "low"

# Some compatible providers reject these. The call still works without them,
# so a refused one is dropped and remembered instead of failing.
OPTIONAL_PARAMS = ("stream_options", "response_format", "reasoning_effort")
_REJECTED_PARAMS: dict[str, set[str]] = {}
_WARNED_UNPRICED: set[str] = set()


class BudgetExceededError(RuntimeError):
    """Raised instead of spending past BUDGET_LIMIT_USD."""


class StructuredOutputError(RuntimeError):
    """The model failed twice to produce JSON matching the schema."""


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


@cache
def get_client() -> OpenAI:
    """One client per process, configured entirely from .env."""
    settings = get_settings()
    if not settings.llm_api_key.get_secret_value():
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and add your key.")
    return OpenAI(
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        timeout=60.0,
        # Retries happen in _with_retries, where each attempt is logged.
        max_retries=0,
    )


def is_reasoning_model(model: str) -> bool:
    """Whether `model` rejects temperature and renames the output cap."""
    return model.startswith(REASONING_MODEL_PREFIXES)


# --------------------------------------------------------------------------- #
# Tokens, cost and the usage log
# --------------------------------------------------------------------------- #


def estimate_tokens(text: str) -> int:
    """Rough token count, at about 4 characters per token."""
    return max(1, len(text) // 4)


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated USD for one call. Unknown models cost 0.0 and warn once."""
    price = get_price(model)
    if price is None:
        if model not in _WARNED_UNPRICED:
            _WARNED_UNPRICED.add(model)
            logger.warning(
                "No price for %r, logging its cost as $0.00. Add it to "
                "MODEL_PRICES in config.py if it is a paid model.",
                model,
            )
        return 0.0
    return (prompt_tokens * price.input_per_m + completion_tokens * price.output_per_m) / 1_000_000


def reference_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """What the same call would have cost on the default paid model."""
    return cost_usd(REFERENCE_MODEL, prompt_tokens, completion_tokens)


_LOG_USAGE = """
INSERT INTO usage_log
    (timestamp, feature, model, prompt_tokens, completion_tokens, latency_ms, cost_usd, estimated)
VALUES (%(timestamp)s, %(feature)s, %(model)s, %(prompt_tokens)s, %(completion_tokens)s,
        %(latency_ms)s, %(cost_usd)s, %(estimated)s)
"""


def log_usage(usage: Usage) -> None:
    """Append one JSON line to data/usage_log.jsonl, or one row to the database."""
    if get_settings().usage_in_database:
        with db.transaction() as conn:
            conn.execute(_LOG_USAGE, usage.model_dump())
        return
    path = get_settings().usage_log_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(usage.model_dump_json() + "\n")


def total_spend_usd() -> float:
    """Sum of estimated cost across the whole usage log."""
    if get_settings().usage_in_database:
        row = db.fetch_one("SELECT coalesce(sum(cost_usd), 0) AS spent FROM usage_log")
        return row["spent"] if row else 0.0
    path = get_settings().usage_log_path
    if not path.is_file():
        return 0.0
    total = 0.0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                total += float(json.loads(line)["cost_usd"])
            except (ValueError, TypeError, KeyError):
                logger.warning("Skipping an unreadable line in %s", path)
    return total


def check_budget() -> float:
    """Refuse to spend past the limit, warn when close. Returns spend so far."""
    settings = get_settings()
    spent = total_spend_usd()
    if spent >= settings.budget_limit_usd:
        raise BudgetExceededError(
            f"Estimated spend ${spent:.4f} has reached the "
            f"${settings.budget_limit_usd:.2f} limit. Raise BUDGET_LIMIT_USD in "
            ".env, or point LLM_BASE_URL at a free provider (Gemini, Groq, "
            "OpenRouter) or a local Ollama."
        )
    if spent >= settings.budget_warn_usd:
        logger.warning(
            "Estimated spend $%.4f is past the $%.2f warning line.",
            spent,
            settings.budget_warn_usd,
        )
    return spent


def _make_usage(
    raw: Any,
    *,
    model: str,
    feature: str,
    latency_ms: int,
    prompt_messages: Sequence[Message],
    completion_text: str,
) -> Usage:
    """Build a Usage row from the provider's usage block, or estimate one."""
    estimated = raw is None
    if raw is None:
        # Some providers omit usage. An estimate keeps the budget guard working.
        prompt_tokens = sum(estimate_tokens(m.get("content") or "") for m in prompt_messages)
        completion_tokens = estimate_tokens(completion_text)
    else:
        prompt_tokens = int(getattr(raw, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(raw, "completion_tokens", 0) or 0)
    return Usage(
        timestamp=datetime.now(UTC),
        feature=feature,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        cost_usd=cost_usd(model, prompt_tokens, completion_tokens),
        estimated=estimated,
    )


# --------------------------------------------------------------------------- #
# Calling the API
# --------------------------------------------------------------------------- #


def _with_retries(call: Callable[[], Any], *, feature: str) -> Any:
    """Retry transient failures with exponential backoff and jitter."""
    delay = 1.0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except RETRYABLE_ERRORS as exc:
            if attempt == MAX_ATTEMPTS:
                logger.error(
                    "%s failed after %d attempts: %s", feature, attempt, type(exc).__name__
                )
                raise
            sleep_for = delay + random.uniform(0, 0.5)
            logger.warning(
                "%s: %s, retrying in %.1fs (attempt %d of %d)",
                feature,
                type(exc).__name__,
                sleep_for,
                attempt,
                MAX_ATTEMPTS,
            )
            time.sleep(sleep_for)
            delay *= 2
    raise AssertionError("unreachable: the loop either returns or raises")


def _build_params(
    *,
    model: str,
    messages: Sequence[Message],
    temperature: float | None,
    max_tokens: int,
    **extra: Any,
) -> dict[str, Any]:
    """Assemble create() kwargs, leaving out whatever this model would reject."""
    params: dict[str, Any] = {"model": model, "messages": list(messages)}
    if is_reasoning_model(model):
        params["max_completion_tokens"] = max_tokens + REASONING_HEADROOM_TOKENS
        params["reasoning_effort"] = REASONING_EFFORT
    else:
        params["max_tokens"] = max_tokens
        if temperature is not None:
            params["temperature"] = temperature
    params.update(extra)
    return params


def _traced_create(params: dict[str, Any], *, feature: str) -> tuple[Any, Step]:
    """create() as a step in the trace. The caller ends the step when the reply is complete."""
    step = start_generation(feature, model=str(params["model"]), messages=params["messages"])
    try:
        return _create(params, feature=feature), step
    except Exception as exc:
        step.fail(exc)
        step.end()
        raise


def _create(params: dict[str, Any], *, feature: str) -> Any:
    """create() with retries, dropping optional params the provider refuses."""
    model = str(params["model"])
    for key in _REJECTED_PARAMS.get(model, set()):
        params.pop(key, None)

    def call() -> Any:
        return get_client().chat.completions.create(**params)

    try:
        return _with_retries(call, feature=feature)
    except BadRequestError as exc:
        refused = [key for key in OPTIONAL_PARAMS if key in params and key in str(exc)]
        if not refused:
            raise
        for key in refused:
            params.pop(key)
            _REJECTED_PARAMS.setdefault(model, set()).add(key)
        logger.warning("%s refused %s; retrying without it.", model, ", ".join(refused))
        return _with_retries(call, feature=feature)


def chat(
    messages: Sequence[Message],
    *,
    feature: str,
    model: str | None = None,
    temperature: float | None = 0.3,
    max_tokens: int = 800,
) -> tuple[str, Usage]:
    """One non-streaming chat call. Returns the reply and what it cost."""
    model = model or get_settings().llm_model
    check_budget()
    params = _build_params(
        model=model, messages=messages, temperature=temperature, max_tokens=max_tokens
    )
    started = time.perf_counter()
    response, step = _traced_create(params, feature=feature)
    latency_ms = int((time.perf_counter() - started) * 1000)

    text = (response.choices[0].message.content or "").strip()
    usage = _make_usage(
        getattr(response, "usage", None),
        model=model,
        feature=feature,
        latency_ms=latency_ms,
        prompt_messages=messages,
        completion_text=text,
    )
    log_usage(usage)
    end_generation(step, usage, text)
    return text, usage


def stream_chat(
    messages: Sequence[Message],
    *,
    feature: str,
    tools: Sequence[dict[str, Any]] | None = None,
    model: str | None = None,
    temperature: float | None = 0.3,
    max_tokens: int = 800,
) -> Generator[str, None, AssistantTurn]:
    """Stream a reply: yields text as it arrives, returns the finished turn.

    The agent loop uses this for every step, because nobody knows in advance
    whether the model will answer or ask for a tool.

    The budget check and the request happen before this returns, so those
    errors surface at once instead of in the middle of an answer.
    """
    model = model or get_settings().llm_model
    check_budget()
    extra: dict[str, Any] = {"tools": list(tools)} if tools else {}
    params = _build_params(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        # Without this a streamed call reports no tokens at all.
        stream_options={"include_usage": True},
        **extra,
    )
    started = time.perf_counter()
    # Retries cover only the request. Retrying once text has arrived would
    # repeat words the customer has already seen.
    stream, step = _traced_create(params, feature=feature)
    return _consume_stream(
        stream,
        step,
        model=model,
        feature=feature,
        started=started,
        prompt_messages=messages,
    )


def _consume_stream(
    stream: Any,
    step: Step,
    *,
    model: str,
    feature: str,
    started: float,
    prompt_messages: Sequence[Message],
) -> Generator[str, None, AssistantTurn]:
    """Yield text pieces, collect tool calls, then log usage and return the turn."""
    pieces: list[str] = []
    calls: dict[int, ToolCall] = {}
    finish_reason: str | None = None
    raw_usage: Any = None
    try:
        for chunk in stream:
            if getattr(chunk, "usage", None):
                raw_usage = chunk.usage
            for choice in chunk.choices or []:
                finish_reason = getattr(choice, "finish_reason", None) or finish_reason
                for part in getattr(choice.delta, "tool_calls", None) or []:
                    _add_tool_call_part(calls, part)
                piece = getattr(choice.delta, "content", None)
                if piece:
                    pieces.append(piece)
                    yield piece
    except BaseException as exc:  # GeneratorExit too: the customer closed the page
        step.fail(exc)
        step.end()
        raise

    latency_ms = int((time.perf_counter() - started) * 1000)
    text = "".join(pieces)
    tool_calls = [calls[index] for index in sorted(calls)]
    usage = _make_usage(
        raw_usage,
        model=model,
        feature=feature,
        latency_ms=latency_ms,
        prompt_messages=prompt_messages,
        completion_text=text + "".join(call.name + call.arguments for call in tool_calls),
    )
    log_usage(usage)
    turn = AssistantTurn(text=text, tool_calls=tool_calls, finish_reason=finish_reason, usage=usage)
    end_generation(step, usage, turn.to_message())
    return turn


def _add_tool_call_part(calls: dict[int, ToolCall], part: Any) -> None:
    """Merge one streamed fragment into the call it belongs to.

    The id and name arrive once; the arguments arrive a few characters at a
    time. Only `index` says which call a fragment belongs to.
    """
    call = calls.setdefault(part.index, ToolCall(id="", name="", arguments=""))
    call.id = part.id or call.id
    if part.function:
        call.name = part.function.name or call.name
        call.arguments += part.function.arguments or ""


# --------------------------------------------------------------------------- #
# Structured output
# --------------------------------------------------------------------------- #


def _strip_code_fence(text: str) -> str:
    """Unwrap a markdown fence, which models add even when told not to."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def generate_structured[T: BaseModel](
    schema: type[T],
    *,
    feature: str,
    system: str,
    user: str,
    model: str | None = None,
    temperature: float | None = 0.2,
    max_tokens: int = 1500,
) -> tuple[T, Usage]:
    """Ask for JSON that validates against `schema`, retrying once on failure.

    The schema goes in the prompt instead of a vendor-specific schema feature,
    so this works on any provider. Pydantic has the final say.
    """
    model = model or get_settings().llm_model
    schema_text = json.dumps(schema.model_json_schema(), indent=2)
    messages: list[Message] = [
        {
            "role": "system",
            "content": system + "\n\n" + render_prompt("json_output", schema=schema_text),
        },
        {"role": "user", "content": user},
    ]

    last_error = ""
    for attempt in (1, 2):
        check_budget()
        params = _build_params(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        started = time.perf_counter()
        response, step = _traced_create(params, feature=feature)
        latency_ms = int((time.perf_counter() - started) * 1000)

        text = (response.choices[0].message.content or "").strip()
        usage = _make_usage(
            getattr(response, "usage", None),
            model=model,
            feature=feature,
            latency_ms=latency_ms,
            prompt_messages=messages,
            completion_text=text,
        )
        log_usage(usage)
        end_generation(step, usage, text)

        try:
            return schema.model_validate_json(_strip_code_fence(text)), usage
        except ValidationError as exc:
            last_error = str(exc)
            logger.warning("%s: invalid JSON on attempt %d of 2", feature, attempt)
            if attempt == 2:
                break
            messages.append({"role": "assistant", "content": text})
            messages.append(
                {"role": "user", "content": render_prompt("json_retry", error=last_error)}
            )

    raise StructuredOutputError(
        f"{feature}: the model did not return valid {schema.__name__} JSON after "
        f"2 attempts. Last validation error:\n{last_error}"
    )
