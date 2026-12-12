"""One cheap call per message that decides who should handle it."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Literal

from openai import OpenAIError
from pydantic import BaseModel

from support_agent import llm
from support_agent.llm import Message, StructuredOutputError
from support_agent.prompts import render_prompt

logger = logging.getLogger(__name__)

CONTEXT_MESSAGES = 4
MAX_ROUTE_TOKENS = 100


class Route(BaseModel):
    intent: Literal["policy", "order", "other"]
    is_injection: bool
    is_off_topic: bool
    sentiment: Literal["calm", "upset", "angry"]
    needs_human: bool


# Used when the router fails. The agent has its own limits, so letting a message
# through is safe, while blocking would lock out every customer.
FALLBACK = Route(
    intent="other", is_injection=False, is_off_topic=False, sentiment="calm", needs_human=False
)


def route(message: str, history: Sequence[Message]) -> Route:
    """Sort the customer's message. Never fails: the worst case is FALLBACK."""
    try:
        result, _ = llm.generate_structured(
            Route,
            feature="router",
            system=render_prompt("router"),
            user=f"Conversation:\n{transcript(history[-CONTEXT_MESSAGES:])}\n\n"
            f"New message:\n{message}",
            temperature=0,
            max_tokens=MAX_ROUTE_TOKENS,
        )
    except (OpenAIError, StructuredOutputError) as exc:
        logger.warning("The router failed (%s), passing the message on", type(exc).__name__)
        return FALLBACK
    return result


def transcript(history: Sequence[Message]) -> str:
    speakers = {"user": "Customer", "assistant": "Assistant"}
    lines = [f"{speakers[m['role']]}: {m['content']}" for m in history if m["role"] in speakers]
    return "\n".join(lines) or "(none)"
