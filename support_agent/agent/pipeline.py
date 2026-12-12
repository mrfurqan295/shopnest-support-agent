"""One chat turn from the customer's message to the last event."""

from __future__ import annotations

import logging
from collections.abc import Generator, Sequence

from support_agent import db
from support_agent.agent.loop import TurnResult, run_turn
from support_agent.agent.tools import ToolContext
from support_agent.llm import BudgetExceededError, Message
from support_agent.schemas import AgentEvent

logger = logging.getLogger(__name__)

BUDGET_TEXT = "This demo has used up its budget for today, so I can't answer right now."
ERROR_TEXT = "Something went wrong on our side. Please try again in a moment."


def respond(
    message: str, *, customer_id: int, history: Sequence[Message] = ()
) -> Generator[AgentEvent, None, TurnResult | None]:
    """Answer one message. Ends with a `done` or an `error` event, and never raises.

    Returns the finished turn, or None after an error.
    """
    try:
        context = ToolContext(
            customer_id=customer_id, today=db.store_today(), history=list(history)
        )
        result = yield from run_turn(message, context)
    except BudgetExceededError:
        yield _error(BUDGET_TEXT)
        return None
    except Exception as exc:
        # Only the type: messages can hold customer data, hosts or request bodies.
        logger.error("A chat turn failed: %s", type(exc).__name__)
        yield _error(ERROR_TEXT)
        return None
    yield AgentEvent(type="done")
    return result


def _error(text: str) -> AgentEvent:
    return AgentEvent(type="error", data={"text": text})
