"""Order lookups. Every query needs the customer's id, so nobody sees another one's order."""

from __future__ import annotations

from support_agent import db
from support_agent.schemas import OrderDetails, OrderSummary, Tracking

TRACKING_UPDATES = 5

# The customer is part of the WHERE clause, not a check afterwards: an order of
# someone else gives the same empty result as one that doesn't exist.
_ORDER = """
SELECT o.id, o.status, o.placed_on, o.shipping_fee, o.total_paid, o.note,
       s.shipped_on, s.expected_on, s.delivered_on,
       (SELECT max(e.happened_at)::date FROM tracking_events e WHERE e.shipment_id = s.id)
           AS last_update_on,
       r.amount AS refund_amount, r.created_on AS refunded_on
FROM orders o
LEFT JOIN shipments s ON s.order_id = o.id
LEFT JOIN refunds r ON r.order_id = o.id
WHERE o.id = %s AND o.customer_id = %s
"""

_ITEMS = """
SELECT p.name, p.category, p.final_sale, i.quantity, i.unit_price
FROM order_items i
JOIN products p ON p.id = i.product_id
WHERE i.order_id = %s
ORDER BY p.name
"""

# The delivery date is listed too: with only the order date, the model called it
# the delivery date.
_LIST = """
SELECT o.id, o.status, o.placed_on, s.delivered_on, o.total_paid,
       array_agg(p.name ORDER BY p.name) AS items
FROM orders o
JOIN order_items i ON i.order_id = o.id
JOIN products p ON p.id = i.product_id
LEFT JOIN shipments s ON s.order_id = o.id
WHERE o.customer_id = %s
GROUP BY o.id, s.id
ORDER BY o.placed_on DESC, o.id DESC
LIMIT %s
"""

_TRACKING = """
SELECT o.id AS order_id, o.status, s.id AS shipment_id, s.carrier, s.tracking_number,
       s.shipped_on, s.expected_on, s.delivered_on
FROM orders o
LEFT JOIN shipments s ON s.order_id = o.id
WHERE o.id = %s AND o.customer_id = %s
"""

_EVENTS = """
SELECT happened_at, location, description
FROM tracking_events
WHERE shipment_id = %s
ORDER BY happened_at DESC, id DESC
LIMIT %s
"""


def get_order(
    order_id: int, *, customer_id: int, conn: db.Connection | None = None
) -> OrderDetails | None:
    """The customer's order, or None. Pass `conn` to read inside an open transaction."""
    if conn is None:
        with db.transaction() as own:
            return get_order(order_id, customer_id=customer_id, conn=own)
    row = conn.execute(_ORDER, (order_id, customer_id)).fetchone()
    if row is None:
        return None
    return OrderDetails(**row, items=conn.execute(_ITEMS, (order_id,)).fetchall())


def list_orders(customer_id: int, *, limit: int) -> list[OrderSummary]:
    """The customer's newest orders."""
    return [OrderSummary(**row) for row in db.fetch_all(_LIST, (customer_id, limit))]


def get_tracking(order_id: int, *, customer_id: int) -> Tracking | None:
    """Carrier, dates and the latest updates, or None if it isn't the customer's order."""
    row = db.fetch_one(_TRACKING, (order_id, customer_id))
    if row is None:
        return None
    events = db.fetch_all(_EVENTS, (row["shipment_id"], TRACKING_UPDATES))
    return Tracking(**row, events=events)
