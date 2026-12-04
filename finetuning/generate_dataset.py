"""
Generates the annotated customer support dataset that the report's fine-tuning pipeline
would train on (report: "1000-entry annotated customer support dataset... labelled with
intent (6 categories), sentiment (3 classes), difficulty (3 levels), and correct answer").

Honest scope note: the report specifies 1000 entries, manually curated from 1500 raw
GPT-4o-generated pairs. We generate 150 template-based entries here instead - large enough
to exercise the full schema and produce a genuine train/val/test split, small enough to
review by hand in the time available. Scaling this to 1000 hand-verified entries is
documented future work (docs/LIMITATIONS.md), not something we claim to have done.

Each entry's `answer` is grounded in the actual knowledge_documents content (not invented),
so the dataset stays consistent with what the Retrieval Agent would actually find.

Usage:
    venv/bin/python finetuning/generate_dataset.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.logging import configure_logging, get_logger  # noqa: E402
from scripts.build_index import load_active_documents  # noqa: E402

logger = get_logger(__name__)

INTENTS = ("refund", "delay", "cancellation", "wrong_item", "policy", "general")
SENTIMENTS = ("positive", "neutral", "negative")
DIFFICULTIES = ("easy", "medium", "hard")

# Query templates per intent, with {order} as an optional placeholder. Multiple phrasings
# per intent give the dataset real lexical variety instead of one query repeated with
# different labels, which would make it useless for actually training anything.
_TEMPLATES: dict[str, list[str]] = {
    "refund": [
        "Can I get a refund for my order{order}?",
        "When will my refund for order{order} be processed?",
        "I'd like store credit instead of a refund for{order}, is that possible?",
        "My refund hasn't shown up yet for order{order}, what's going on?",
        "Do I get the shipping fee refunded too for order{order}?",
    ],
    "delay": [
        "My order{order} is taking longer than expected, what's happening?",
        "Why hasn't order{order} arrived yet?",
        "The delivery for{order} is delayed, when will it actually come?",
        "Order{order} shows no tracking movement in days, is it lost?",
        "Will I be compensated for the delay on order{order}?",
    ],
    "cancellation": [
        "I want to cancel order{order} before it ships.",
        "Can I still cancel{order} even though it already shipped?",
        "How do I cancel a cash on delivery order{order}?",
        "I need to cancel just one item from order{order}, not the whole thing.",
        "Order{order} was cancelled automatically, why did that happen?",
    ],
    "wrong_item": [
        "I received the wrong product for order{order}.",
        "The size is wrong for the item in order{order}.",
        "An item is missing from my order{order}.",
        "What I got for order{order} doesn't match the description at all.",
        "Can I get an advance exchange for the wrong item in order{order}?",
    ],
    "policy": [
        "What languages does customer support work in?",
        "How long is the return window for loyalty members?",
        "Is cash on delivery available for large orders?",
        "Can I get a GST invoice for my purchase?",
        "How do I escalate a complaint to a senior agent?",
    ],
    "general": [
        "Hi, I have a question.",
        "Hello, is anyone available to help?",
        "Thanks for your help earlier!",
        "Good morning, quick question for you.",
        "I'm not sure who to ask about this.",
    ],
}

_SENTIMENT_PREFIXES = {
    "negative": ["This is really frustrating - ", "I'm quite upset - ", "Honestly, this is unacceptable - "],
    "neutral": ["", "", "Quick question: "],
    "positive": ["Thanks in advance! ", "Hope you're doing well - ", "No rush, but "],
}


def _pick_order_id() -> str:
    return f" ORD{random.randint(10001, 10030)}"


def _answer_for(intent: str, kb_by_category: dict[str, list[dict]]) -> str:
    if intent == "general":
        return "Thanks for reaching out - how can I help you today?"
    candidates = kb_by_category.get(intent, [])
    if not candidates:
        return "Let me look into our policy on this and get back to you."
    doc = random.choice(candidates)
    return doc["content"]


def generate_dataset(n: int = 150, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    documents = load_active_documents()
    kb_by_category: dict[str, list[dict]] = {}
    for doc in documents:
        kb_by_category.setdefault(doc["category"], []).append(doc)

    entries = []
    per_intent = max(1, n // len(INTENTS))
    entry_id = 1

    for intent in INTENTS:
        for _ in range(per_intent):
            template = rng.choice(_TEMPLATES[intent])
            order_clause = _pick_order_id() if "{order}" in template and rng.random() < 0.6 else ""
            query_body = template.format(order=order_clause if "{order}" in template else "")
            if "{order}" in template and not order_clause:
                query_body = template.format(order="")

            sentiment = rng.choices(SENTIMENTS, weights=[20, 55, 25])[0]
            prefix = rng.choice(_SENTIMENT_PREFIXES[sentiment])
            query = prefix + query_body

            # difficulty heuristic: presence of an order ID and query length are real,
            # checkable proxies for how much context-gathering the query requires - not
            # arbitrary random assignment
            has_order = bool(order_clause)
            difficulty = "hard" if (has_order and len(query) > 80) else "medium" if has_order else "easy"

            entries.append(
                {
                    "id": entry_id,
                    "query": query,
                    "intent": intent,
                    "sentiment": sentiment,
                    "difficulty": difficulty,
                    "answer": _answer_for(intent, kb_by_category),
                }
            )
            entry_id += 1

    rng.shuffle(entries)
    for i, entry in enumerate(entries, start=1):
        entry["id"] = i
    return entries


def split_dataset(entries: list[dict], train_frac=0.7, val_frac=0.15) -> dict[str, list[dict]]:
    n = len(entries)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)
    return {
        "train": entries[:train_end],
        "validation": entries[train_end:val_end],
        "test": entries[val_end:],
    }


if __name__ == "__main__":
    configure_logging()
    dataset = generate_dataset()
    splits = split_dataset(dataset)

    output_dir = PROJECT_ROOT / "data" / "annotated_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_entries in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        with path.open("w") as f:
            for entry in split_entries:
                f.write(json.dumps(entry) + "\n")
        logger.info("dataset_split_written", split=split_name, count=len(split_entries), path=str(path))

    logger.info("dataset_generation_complete", total=len(dataset))
