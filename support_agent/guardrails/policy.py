"""The store's refund rules. The model can explain them, but only this code applies them.

data/help_center/refund-policy.md says the same in words, and a test compares the numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from decimal import Decimal

from support_agent.schemas import CatalogItem, OrderDetails, OrderLine, PolicyDecision

REFUND_WINDOW_DAYS = 30
ELECTRONICS_WINDOW_DAYS = 15
APPROVAL_ABOVE = Decimal("200.00")
LOST_AFTER_DAYS = 10


def check_refund(
    order: OrderDetails,
    *,
    today: date,
    amount: Decimal | None = None,
    items: Sequence[OrderLine] = (),
) -> PolicyDecision:
    """Whether `order` can be refunded today.

    No `items` means the whole order, and no `amount` means as much as possible.
    """
    if amount is not None and amount <= 0:
        return _deny("invalid_amount", "The refund amount must be more than $0.")
    if order.status == "refunded":
        return _deny(
            "already_refunded",
            f"Order {order.id} already had a refund, and each order can have only one.",
        )
    if order.status == "cancelled":
        return _deny(
            "already_cancelled",
            f"Order {order.id} was cancelled, and the payment was returned in full.",
        )
    if amount is not None and amount > order.total_paid:
        return _deny(
            "more_than_paid",
            f"The most we can refund for order {order.id} is the ${order.total_paid} paid for it.",
        )
    if len(items) == len(order.items):
        items = ()
    if items:
        price = min(sum((item.total for item in items), Decimal(0)), order.total_paid)
        amount = price if amount is None else min(amount, price)
    if order.shipped_on is None:
        return _check_cancellation(order, amount)
    if order.delivered_on is None:
        return _check_on_the_way(order, today)
    return _check_return(order, order.delivered_on, today, amount, items)


def refund_deadlines(order: OrderDetails) -> dict[str, date]:
    """The last day each item of a delivered order can be refunded. Final sale has none."""
    if order.delivered_on is None:
        return {}
    return {
        item.name: order.delivered_on + timedelta(days=refund_window(item))
        for item in order.items
        if not item.final_sale
    }


def in_words(day: date) -> str:
    """December 12, 2026. The model misreads dates such as 2026-12-12."""
    return f"{day:%B} {day.day}, {day.year}"


def is_lost(last_update: date, today: date) -> bool:
    """Whether a package that hasn't arrived has been silent for too long."""
    return (today - last_update).days >= LOST_AFTER_DAYS


def _check_cancellation(order: OrderDetails, amount: Decimal | None) -> PolicyDecision:
    if amount is not None and amount != order.total_paid:
        return _deny(
            "cancel_whole_order",
            f"Order {order.id} hasn't shipped yet, so it can only be cancelled as a whole, "
            f"for the full ${order.total_paid}.",
        )
    return _allow(
        order.total_paid,
        f"Order {order.id} hasn't shipped yet, so it can be cancelled for a full refund.",
        cancels_order=True,
    )


def _check_on_the_way(order: OrderDetails, today: date) -> PolicyDecision:
    last_update = order.last_update_on or order.shipped_on
    assert last_update is not None
    if is_lost(last_update, today):
        return PolicyDecision(
            outcome="needs_human",
            code="lost_package",
            reason=f"Order {order.id} has had no tracking update for {LOST_AFTER_DAYS} days or "
            "more, so we treat it as lost. A member of our team has to handle it.",
        )
    return _deny(
        "not_delivered",
        f"Order {order.id} is still on its way. It can be returned once it has been delivered.",
    )


def _check_return(
    order: OrderDetails,
    delivered_on: date,
    today: date,
    amount: Decimal | None,
    items: Sequence[OrderLine],
) -> PolicyDecision:
    problems = {item.name: _problem(item, delivered_on, today) for item in order.items}
    refundable = [item for item in order.items if not problems[item.name]]
    refused = " ".join(text for text in problems.values() if text)

    if not refundable:
        only_final_sale = all(item.final_sale for item in order.items)
        return _deny("final_sale" if only_final_sale else "window_closed", refused)

    if len(refundable) == len(order.items):
        most = order.total_paid
    else:
        # Part of an order gives back the item prices, without the shipping fee.
        most = min(sum((item.total for item in refundable), Decimal(0)), order.total_paid)
        if amount is None or amount > most or any(problems[item.name] for item in items):
            names = ", ".join(item.name for item in refundable)
            return _deny(
                "partly_refundable",
                f"{refused} Still refundable: {names}, for up to ${most}.",
            )
    return _allow(
        most if amount is None else amount, f"Order {order.id} is inside its refund window."
    )


def _problem(item: OrderLine, delivered_on: date, today: date) -> str | None:
    """Why this item can't come back, or None if it can."""
    if item.final_sale:
        return f"{item.name} is a final sale item, which can't be refunded."
    last_day = delivered_on + timedelta(days=refund_window(item))
    if today > last_day:
        return (
            f"The refund window of {refund_window(item)} days for {item.name} "
            f"ended on {in_words(last_day)}."
        )
    return None


def _deny(code: str, reason: str) -> PolicyDecision:
    return PolicyDecision(outcome="deny", code=code, reason=reason)


def refund_window(item: OrderLine | CatalogItem) -> int:
    """Days from delivery."""
    return ELECTRONICS_WINDOW_DAYS if item.category == "electronics" else REFUND_WINDOW_DAYS


def _allow(amount: Decimal, reason: str, *, cancels_order: bool = False) -> PolicyDecision:
    if amount > APPROVAL_ABOVE:
        return PolicyDecision(
            outcome="needs_human",
            code="over_limit",
            reason=f"Refunds over ${APPROVAL_ABOVE:.0f} are checked by a member of our team first.",
            amount=amount,
            cancels_order=cancels_order,
        )
    return PolicyDecision(
        outcome="allow", code="ok", reason=reason, amount=amount, cancels_order=cancels_order
    )
