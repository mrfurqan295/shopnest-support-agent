"""Passing a conversation on to a human."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from openai import OpenAIError

from support_agent import actions, llm
from support_agent.agent.router import transcript
from support_agent.llm import Message
from support_agent.prompts import render_prompt
from support_agent.schemas import PendingAction, TicketPayload

logger = logging.getLogger(__name__)


def prepare_ticket(
    message: str, *, customer_id: int, history: Sequence[Message], reason: str
) -> PendingAction:
    """A ticket with a case summary, ready for the customer to confirm."""
    summary = _summarize(message, history) or f"The customer wrote: {message[:500]}"
    return actions.propose(TicketPayload(reason=reason, summary=summary), customer_id=customer_id)


def _summarize(message: str, history: Sequence[Message]) -> str:
    conversation = transcript([*history, {"role": "user", "content": message}])
    try:
        summary, _ = llm.chat(
            [
                {"role": "system", "content": render_prompt("handoff")},
                {"role": "user", "content": f"Conversation:\n{conversation}"},
            ],
            feature="handoff",
            temperature=0.2,
            max_tokens=150,
        )
    except OpenAIError as exc:
        # The customer still gets a person, who just has to read the message itself.
        logger.warning("The case summary failed (%s)", type(exc).__name__)
        return ""
    return summary
