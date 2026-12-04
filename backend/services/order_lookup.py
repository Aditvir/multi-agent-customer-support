"""
Order lookup - backs the Action Agent (report FR-9: "execute external actions such as
order tracking and refund checking").

This queries our own `orders` table directly rather than an external e-commerce API,
because we don't have credentials for a real one (see docs/LIMITATIONS.md). The function
signature and return shape are what matter architecturally: `lookup_order` is the seam
where a real integration (an HTTP call to an actual order-management API) would slot in
without changing backend/agents/action_agent.py at all.
"""
from __future__ import annotations

from sqlalchemy.exc import OperationalError

from backend.core.logging import get_logger
from backend.db.models import Order
from backend.db.session import SessionLocal

logger = get_logger(__name__)


class OrderLookupUnavailable(Exception):
    """Raised when the order lookup couldn't complete due to an infrastructure failure
    (e.g. the database is unreachable) - distinct from 'order not found', which is a normal,
    expected outcome. Callers (action_agent.py) handle these two cases differently: a DB
    outage should degrade the response gracefully (NFR-9: 'tolerate failures without
    complete shutdown'), not be presented to the customer as if their order simply doesn't
    exist."""


def verify_order_owner(order_id: str, email: str) -> bool:
    """True only if `order_id` exists AND its email matches. Deliberately returns a bare bool, so
    the stored email never travels into the agent state, the prompt, or the API response."""
    db = SessionLocal()
    try:
        row = db.query(Order.customer_email).filter(Order.order_id == order_id.upper()).first()
        return row is not None and row[0].strip().lower() == email.strip().lower()
    except OperationalError:
        logger.error("order_verification_database_unavailable", order_id=order_id, exc_info=True)
        raise OrderLookupUnavailable(f"Database unavailable while verifying {order_id}")
    finally:
        db.close()


def lookup_order(order_id: str) -> dict | None:
    db = SessionLocal()
    try:
        order = db.query(Order).filter(Order.order_id == order_id.upper()).first()
        if order is None:
            return None
        return {
            "order_id": order.order_id,
            "product_name": order.product_name,
            "status": order.status.value,
            "amount_inr": order.amount_inr,
            "order_date": order.order_date.isoformat(),
            "expected_delivery_date": (
                order.expected_delivery_date.isoformat() if order.expected_delivery_date else None
            ),
            "refund_eligible": order.refund_eligible,
            "refund_status": order.refund_status.value,
        }
    except OperationalError:
        logger.error("order_lookup_database_unavailable", order_id=order_id, exc_info=True)
        raise OrderLookupUnavailable(f"Database unavailable while looking up {order_id}")
    finally:
        db.close()
