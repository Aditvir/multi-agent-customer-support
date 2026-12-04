"""
Seeds the database with:
  1. Knowledge base documents (data/knowledge_base/kb_documents.json) -> KnowledgeDocument
  2. Mock order data -> Order

The mock orders stand in for a real e-commerce backend we don't have API credentials for
(see docs/LIMITATIONS.md). They're deterministic (fixed random seed) so the demo scenario
in the project's own PPT ("Mera package delay ho gaya hai...") has a real, reproducible
order behind it - order ORD10007 is intentionally seeded as delayed for that exact demo.

Usage:
    venv/bin/python scripts/seed_db.py [--reset]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.logging import configure_logging, get_logger  # noqa: E402
from backend.db.models import KnowledgeDocument, Order, OrderStatus, RefundStatus  # noqa: E402
from backend.db.session import Base, SessionLocal, engine  # noqa: E402

logger = get_logger(__name__)

PRODUCTS = [
    "Wireless Bluetooth Earbuds", "Cotton Bedsheet Set", "Stainless Steel Cookware Set",
    "Running Shoes", "Laptop Backpack", "Smartwatch", "Kids Storybook Set",
    "Electric Kettle", "Yoga Mat", "Formal Shirt (Pack of 2)", "LED Desk Lamp",
    "Air Fryer", "Bluetooth Speaker", "Office Chair", "Denim Jacket",
    "Skincare Combo Kit", "Wall Clock", "Mixer Grinder", "Study Table",
    "Wireless Mouse", "Trolley Bag", "Non-Stick Tawa", "Sports Cap", "Sunglasses",
    "Bookshelf (3-tier)", "Ceramic Dinner Set", "Handbag", "Wired Earphones",
    "Table Lamp", "Cricket Bat",
]

FIRST_NAMES = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Arjun", "Sanya",
               "Karan", "Isha", "Aditya", "Meera", "Rahul", "Divya", "Siddharth"]
LAST_NAMES = ["Sharma", "Verma", "Gupta", "Reddy", "Iyer", "Nair", "Singh", "Khanna",
              "Patel", "Joshi"]


def _build_orders(n: int = 30) -> list[dict]:
    rng = random.Random(42)  # fixed seed -> reproducible demo data
    orders = []
    today = datetime(2026, 8, 12)

    for i in range(1, n + 1):
        order_id = f"ORD{10000 + i}"
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        email = f"{name.lower().replace(' ', '.')}@example.com"
        product = rng.choice(PRODUCTS)
        amount = round(rng.uniform(299, 8999), 2)
        order_date = today - timedelta(days=rng.randint(1, 20))

        status = rng.choices(
            list(OrderStatus),
            weights=[15, 25, 15, 40, 5],  # placed, shipped, delayed, delivered, cancelled
        )[0]

        expected_delivery = order_date + timedelta(days=rng.randint(3, 7))
        refund_status = RefundStatus.NONE
        if status == OrderStatus.DELIVERED and rng.random() < 0.2:
            refund_status = rng.choice(
                [RefundStatus.REQUESTED, RefundStatus.PROCESSING, RefundStatus.COMPLETED]
            )

        orders.append(
            dict(
                order_id=order_id,
                customer_name=name,
                customer_email=email,
                product_name=product,
                amount_inr=amount,
                status=status,
                refund_eligible=status in (OrderStatus.DELIVERED, OrderStatus.SHIPPED),
                refund_status=refund_status,
                order_date=order_date,
                expected_delivery_date=expected_delivery,
            )
        )

    # Order #7 (ORD10007) is overridden in-place to deterministically match the PPT's exact
    # demo scenario: a delayed order whose expected delivery date has already passed, so
    # "is my package delayed" is true when the demo script queries it.
    orders[6].update(
        order_id="ORD10007",
        customer_name="Rohan Verma",
        customer_email="rohan.verma@example.com",
        product_name="Wireless Bluetooth Earbuds",
        amount_inr=1499.0,
        status=OrderStatus.DELAYED,
        refund_eligible=True,
        refund_status=RefundStatus.NONE,
        order_date=today - timedelta(days=9),
        expected_delivery_date=today - timedelta(days=2),
    )
    return orders


def seed(reset: bool = False) -> None:
    configure_logging()

    if reset:
        logger.info("dropping_all_tables")
        Base.metadata.drop_all(bind=engine)
        Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    try:
        existing_docs = db.query(KnowledgeDocument).count()
        if existing_docs == 0:
            kb_path = PROJECT_ROOT / "data" / "knowledge_base" / "kb_documents.json"
            docs = json.loads(kb_path.read_text())
            for doc in docs:
                db.add(KnowledgeDocument(**doc))
            db.commit()
            logger.info("knowledge_base_seeded", count=len(docs))
        else:
            logger.info("knowledge_base_already_seeded", count=existing_docs)

        existing_orders = db.query(Order).count()
        if existing_orders == 0:
            orders = _build_orders()
            for order in orders:
                db.add(Order(**order))
            db.commit()
            logger.info("orders_seeded", count=len(orders))
        else:
            logger.info("orders_already_seeded", count=existing_orders)
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Drop and recreate all tables first")
    args = parser.parse_args()
    seed(reset=args.reset)
