"""Changes to the shop's data. They wait here until the customer clicks Confirm.

The model can only call `propose`. `confirm` is reached through the API, so no
text in a chat can make it run.
"""

from __future__ import annotations

from datetime import date
from uuid import UUID

from psycopg.types.json import Jsonb
from pydantic import TypeAdapter

from support_agent import db, orders
from support_agent.guardrails.policy import check_refund
from support_agent.schemas import (
    ActionResult,
    Payload,
    PendingAction,
    RefundPayload,
    TicketPayload,
)

EXPIRES_AFTER_MINUTES = 15

_PAYLOAD: TypeAdapter[RefundPayload | TicketPayload] = TypeAdapter(Payload)

# IS NOT DISTINCT FROM, because a ticket may have no order.
_REPLACE_OLD = """
UPDATE pending_actions SET status = 'cancelled'
WHERE customer_id = %s AND kind = %s AND status = 'pending'
  AND payload ->> 'order_id' IS NOT DISTINCT FROM %s
"""

_INSERT = """
INSERT INTO pending_actions (customer_id, kind, payload, expires_at)
VALUES (%s, %s, %s, now() + make_interval(mins => %s))
RETURNING id
"""

# FOR UPDATE makes a second click wait until the first one has finished.
_LOCK = """
SELECT payload, status, expires_at < now() AS expired
FROM pending_actions
WHERE id = %s AND customer_id = %s
FOR UPDATE
"""


def propose(payload: RefundPayload | TicketPayload, *, customer_id: int) -> PendingAction:
    """Save an action for the customer to confirm. Replaces an older one for the same order."""
    order_id = None if payload.order_id is None else str(payload.order_id)
    with db.transaction() as conn:
        conn.execute(_REPLACE_OLD, (customer_id, payload.kind, order_id))
        row = conn.execute(
            _INSERT,
            (
                customer_id,
                payload.kind,
                Jsonb(payload.model_dump(mode="json")),
                EXPIRES_AFTER_MINUTES,
            ),
        ).fetchone()
    assert row is not None
    return PendingAction(id=row["id"], kind=payload.kind, summary=_summary(payload))


def confirm(action_id: UUID, *, customer_id: int) -> ActionResult:
    """Run a pending action once, if it is this customer's and the rules still allow it."""
    today = db.store_today()
    with db.transaction() as conn:
        row = conn.execute(_LOCK, (action_id, customer_id)).fetchone()
        if row is None:
            return _not_found()
        if row["status"] != "pending":
            return _not_pending()
        if row["expired"]:
            _set_status(conn, action_id, "cancelled")
            return ActionResult(
                status="expired", message="This request has expired. Please ask for it again."
            )
        payload = _PAYLOAD.validate_python(row["payload"])
        if isinstance(payload, TicketPayload):
            result = _create_ticket(conn, payload, customer_id)
        else:
            result = _create_refund(conn, payload, customer_id, today)
        _set_status(conn, action_id, "confirmed" if result.status == "done" else "cancelled")
        return result


def cancel(action_id: UUID, *, customer_id: int) -> ActionResult:
    with db.transaction() as conn:
        row = conn.execute(_LOCK, (action_id, customer_id)).fetchone()
        if row is None:
            return _not_found()
        if row["status"] != "pending":
            return _not_pending()
        _set_status(conn, action_id, "cancelled")
    return ActionResult(status="cancelled", message="Cancelled. Nothing was changed.")


def _create_refund(
    conn: db.Connection, payload: RefundPayload, customer_id: int, today: date
) -> ActionResult:
    conn.execute("SELECT 1 FROM orders WHERE id = %s FOR UPDATE", (payload.order_id,))
    order = orders.get_order(payload.order_id, customer_id=customer_id, conn=conn)
    if order is None:
        return ActionResult(status="refused", message="We couldn't find that order.")
    # Minutes may have passed since the offer, and the payload is only a request.
    decision = check_refund(order, today=today, amount=payload.amount)
    if decision.outcome != "allow":
        return ActionResult(status="refused", message=decision.reason)

    conn.execute(
        "INSERT INTO refunds (order_id, amount, reason, created_on) VALUES (%s, %s, %s, %s)",
        (order.id, decision.amount, payload.reason, today),
    )
    conn.execute(
        "UPDATE orders SET status = %s WHERE id = %s",
        ("cancelled" if decision.cancels_order else "refunded", order.id),
    )
    if decision.cancels_order:
        message = f"Order {order.id} is cancelled, and ${decision.amount} will be refunded."
    else:
        message = f"Your refund of ${decision.amount} for order {order.id} is on its way."
    return ActionResult(status="done", message=message)


def _create_ticket(conn: db.Connection, payload: TicketPayload, customer_id: int) -> ActionResult:
    # The subquery drops an order id that isn't this customer's.
    row = conn.execute(
        "INSERT INTO tickets (customer_id, order_id, reason, summary) "
        "VALUES (%s, (SELECT id FROM orders WHERE id = %s AND customer_id = %s), %s, %s) "
        "RETURNING id",
        (customer_id, payload.order_id, customer_id, payload.reason, payload.summary),
    ).fetchone()
    assert row is not None
    return ActionResult(
        status="done",
        message=f"Ticket {row['id']} is open. Our team will reply within 1 business day.",
    )


def _summary(payload: RefundPayload | TicketPayload) -> str:
    if isinstance(payload, TicketPayload):
        about = f" about order {payload.order_id}" if payload.order_id else ""
        return f"Send your case{about} to our support team"
    if payload.cancels_order:
        return f"Cancel order {payload.order_id} and refund ${payload.amount}"
    what = f"{', '.join(payload.items)} from " if payload.items else ""
    return f"Refund ${payload.amount} for {what}order {payload.order_id}"


def _set_status(conn: db.Connection, action_id: UUID, status: str) -> None:
    conn.execute("UPDATE pending_actions SET status = %s WHERE id = %s", (status, action_id))


def _not_found() -> ActionResult:
    return ActionResult(status="not_found", message="We couldn't find that request.")


def _not_pending() -> ActionResult:
    return ActionResult(status="not_pending", message="This request was already handled.")
