"""One chat turn from the customer's message to the last event.

The cheap checks come first: card numbers, known attacks, then one router call.
Only what is left reaches the agent.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Sequence

from support_agent import cache, db
from support_agent.agent.handoff import prepare_ticket
from support_agent.agent.loop import TurnResult, run_turn
from support_agent.agent.router import route
from support_agent.agent.tools import ToolContext
from support_agent.cache import CachedAnswer
from support_agent.guardrails.injection import looks_like_injection
from support_agent.guardrails.pii import redact_cards
from support_agent.llm import BudgetExceededError, Message
from support_agent.observability import span
from support_agent.schemas import AgentEvent

logger = logging.getLogger(__name__)

AgentTurn = Callable[[str, ToolContext], Generator[AgentEvent, None, TurnResult]]

BUDGET_TEXT = "This demo has used up its budget for today, so I can't answer right now."
INJECTION_TEXT = (
    "I can't help with that. I can answer questions about ShopNest and its products, look up "
    "your orders and prepare refunds."
)
OFF_TOPIC_TEXT = (
    "I can only help with ShopNest: our products, orders, delivery, returns, refunds and how "
    "our store works."
)
HANDOFF_TEXT = (
    "I'm sorry about the trouble. I've written down your case for our support team. "
    "Press Confirm below to send it, and a person will get back to you."
)
ERROR_TEXT = "Something went wrong on our side. Please try again in a moment."


def respond(
    message: str,
    *,
    customer_id: int,
    history: Sequence[Message] = (),
    agent: AgentTurn | None = None,
) -> Generator[AgentEvent, None, TurnResult | None]:
    """Answer one message. Ends with a `done` or an `error` event, and never raises.

    Returns the finished turn, or None after an error. `agent` replaces the agent
    loop, so the evals can compare another one behind the same checks.
    """
    with span("chat_turn", input=message) as step:
        try:
            result = yield from _handle(
                redact_cards(message), customer_id, history, agent or run_turn
            )
        except Exception as exc:
            step.fail(exc)
            # Only the type: messages can hold customer data, hosts or request bodies.
            logger.error("A chat turn failed: %s", type(exc).__name__)
            yield _error(BUDGET_TEXT if isinstance(exc, BudgetExceededError) else ERROR_TEXT)
            return None
        step.update(output=result.text)
    yield AgentEvent(type="done")
    return result


def _handle(
    message: str, customer_id: int, history: Sequence[Message], agent: AgentTurn
) -> Generator[AgentEvent, None, TurnResult]:
    if looks_like_injection(message):
        return (yield from _refuse(INJECTION_TEXT))
    # A follow-up means something else in every conversation, so only first messages
    # are cached. A question stored word for word has already passed the router.
    if not history and (known := cache.lookup(message, exact_only=True)):
        return (yield from _replay(known))
    decision = route(message, history)
    if decision.is_injection:
        return (yield from _refuse(INJECTION_TEXT))
    # Before the off-topic check: an angry message with no question still needs a person.
    if decision.needs_human or decision.sentiment == "angry":
        reason = "customer_request" if decision.needs_human else "complaint"
        return (yield from _hand_over(message, customer_id, history, reason))
    if decision.is_off_topic:
        return (yield from _refuse(OFF_TOPIC_TEXT))

    cacheable = decision.intent == "policy" and not history
    if cacheable and (known := cache.lookup(message)):
        return (yield from _replay(known))
    context = ToolContext(customer_id=customer_id, today=db.store_today(), history=list(history))
    result = yield from agent(message, context)
    if cacheable and result.citations and not context.used_customer_data:
        cache.store(message, result.text, result.citations)
    return result


def _replay(known: CachedAnswer) -> Generator[AgentEvent, None, TurnResult]:
    yield AgentEvent(type="token", data={"text": known.answer})
    for citation in known.citations:
        yield AgentEvent(type="citation", data=citation.model_dump())
    return TurnResult(known.answer, known.citations)


def _refuse(text: str) -> Generator[AgentEvent, None, TurnResult]:
    yield AgentEvent(type="token", data={"text": text})
    return TurnResult(text, remember=False)


def _hand_over(
    message: str, customer_id: int, history: Sequence[Message], reason: str
) -> Generator[AgentEvent, None, TurnResult]:
    yield AgentEvent(type="status", data={"text": "Preparing your case for our team…"})
    ticket = prepare_ticket(message, customer_id=customer_id, history=history, reason=reason)
    yield AgentEvent(type="token", data={"text": HANDOFF_TEXT})
    yield AgentEvent(type="pending_action", data=ticket.model_dump(mode="json"))
    return TurnResult(HANDOFF_TEXT, pending=[ticket])


def _error(text: str) -> AgentEvent:
    return AgentEvent(type="error", data={"text": text})
