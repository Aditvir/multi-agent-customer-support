"""
Dataset v2: a larger, more varied annotated dataset whose training prompts are *identical*
to what the model sees in production.

Why v2 exists (see docs/DECISIONS.md, "Dataset v2"):
  - v1 (finetuning/generate_dataset.py) had 150 entries built from 5 query templates per
    intent, answers sampled at random from same-category documents, and a random split in
    which the same templates appeared in train and test.
  - v1 trained the model on `query -> answer` only. At inference, response_agent.py hands
    the model retrieved policy text and order details too. The model was never trained to
    read that context, which is the likely cause of its low keyword coverage.

How v2 is built (a distillation pipeline; the "teacher" is a stronger hosted LLM):
  1. plan     - a deterministic grid of scenarios: intent x sentiment x language style
                (English / Devanagari Hindi / romanised Hinglish) x order situation
                (order found / no order ID / order not found / lookup outage / none needed).
  2. queries  - the teacher writes realistic customer messages for each scenario.
  3. answers  - for each message the REAL pipeline code (orchestrator -> hybrid retriever ->
                action agent -> response agent) assembles the exact system + user prompt;
                the teacher then answers that prompt. The student is trained on the same
                prompt it will see in production.
  4. build    - automatic validation (language, grounding of every number, order-handling
                behaviour), near-duplicate removal, a stratified split whose validation/test
                rows are forced to be dissimilar from training rows, and a stratified
                sample written to review_sample.csv for human review.
  5. review   - applies the team's verdicts from the CSV and marks reviewed rows.

Every stage is resumable (append-only JSONL checkpoints), so a rate limit or crash loses
nothing.

Routing note: prompts are assembled with the *gold* intent, not the keyword classifier's.
The classifier is known to be imperfect (and is itself being evaluated against this
dataset); training the model to refuse whenever the classifier mis-routes would teach the
classifier's failures. The classifier's own prediction is stored as `classifier_intent`.

Usage (from the project root, venv active):
    python -m finetuning.generate_dataset_v2 plan
    python -m finetuning.generate_dataset_v2 queries  --provider groq --limit 5   # pilot
    python -m finetuning.generate_dataset_v2 queries  --provider groq
    python -m finetuning.generate_dataset_v2 answers  --provider groq
    python -m finetuning.generate_dataset_v2 build
    python -m finetuning.generate_dataset_v2 review
    # offline smoke test of the whole pipeline, no API key needed:
    python -m finetuning.generate_dataset_v2 all --provider fake --total 60
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from finetuning import dataset_validation as dv  # noqa: E402

OUT_DIR = PROJECT_ROOT / "data" / "annotated_dataset_v2"
WORK_DIR = OUT_DIR / "work"

# --------------------------------------------------------------------------------------
# Scenario grid
# --------------------------------------------------------------------------------------

INTENT_TARGETS = {
    "refund": 200,
    "delay": 200,
    "cancellation": 170,
    "wrong_item": 170,
    "policy": 220,
    "order_status": 140,
    "general": 100,
}
STYLE_WEIGHTS = {"en": 0.65, "hi": 0.15, "hinglish": 0.20}
SENTIMENT_WEIGHTS = {"negative": 0.30, "neutral": 0.50, "positive": 0.20}

_ORDER_MODES = {"order_found": 0.62, "no_order_id": 0.25, "order_not_found": 0.08, "lookup_unavailable": 0.05}
_STATUS_MODES = {"order_found": 0.75, "no_order_id": 0.15, "order_not_found": 0.07, "lookup_unavailable": 0.03}
MODE_WEIGHTS = {
    "refund": _ORDER_MODES,
    "delay": _ORDER_MODES,
    "cancellation": _ORDER_MODES,
    "wrong_item": _ORDER_MODES,
    "order_status": _STATUS_MODES,
    "policy": {"no_order_needed": 0.9, "order_found": 0.1},
    "general": {"no_order_needed": 1.0},
}
ORDER_MODES_WITH_ID = {"order_found", "order_not_found", "lookup_unavailable"}

INTENT_DESCRIPTIONS = {
    "refund": "asking about getting money back (status, timing, method, amount)",
    "delay": "a late, stuck or apparently-lost delivery",
    "cancellation": "cancelling or modifying an order",
    "wrong_item": "receiving a wrong, missing, damaged or not-as-described item",
    "policy": "a general question about store policy, rules or how support works",
    "order_status": "asking where an order is or when it will arrive",
    "general": "a greeting, thanks, small talk or a vague message with no specific request",
}

SITUATIONS = {
    "refund": [
        "refund hasn't arrived although the return was already picked up",
        "where the refund will be credited (original payment method vs another)",
        "how to track the status of a refund",
        "refund on an EMI or Pay Later purchase",
        "whether shipping charges are refunded too",
        "refund after cancelling a prepaid order",
        "gift card or Amazon Pay balance refund",
        "refund for a cash-on-delivery order (no card involved)",
        "refund amount looks lower than what was paid",
        "refund owed because delivery was late",
    ],
    "delay": [
        "package hasn't arrived by the promised date",
        "courier attempted delivery but the customer was unavailable",
        "tracking says delivered but the customer never received it",
        "a guaranteed-delivery order that is late, asking about compensation",
        "tracking hasn't updated for several days",
        "what to do before contacting support about a late package",
        "delay during a festival or sale rush",
        "how to request a refund because delivery was late",
    ],
    "cancellation": [
        "cancel an order before it ships",
        "order already shipped, can it still be cancelled",
        "cancel just one item from a multi-item order",
        "cancel a cash-on-delivery order",
        "order shows cancelled but the customer never cancelled it",
        "change the address or quantity before it ships",
        "whether cancelling costs anything",
        "one item in a combined shipment should be cancelled",
        "cancel an order placed with a third-party seller",
    ],
    "wrong_item": [
        "received a completely different product",
        "wrong size or colour delivered",
        "an item is missing from the package",
        "product arrived damaged or defective",
        "wants a free replacement instead of a refund",
        "how long the return or replacement window is",
        "third-party seller refuses to help (A-to-Z Guarantee)",
        "product doesn't match the listing description",
        "device stopped working soon after delivery",
    ],
    "policy": [
        "what languages the support team speaks",
        "customer support hours and weekend availability",
        "how to get a GST invoice",
        "Prime or loyalty membership return benefits",
        "which product categories cannot be returned",
        "how to return a gift someone else sent",
        "how long a return takes to process",
        "account restrictions caused by too many returns or cancellations",
        "ordering from outside India",
        "how to escalate an unresolved complaint to a senior agent",
        "price protection or price-match request after a price drop",
        "extended warranty or protection plans",
        "how to contact customer service",
        "checking whether an item is returnable before buying",
    ],
    "order_status": [
        "where the order is right now",
        "the expected delivery date",
        "whether the order has shipped yet",
        "how to track the package",
        "order placed but no update since",
        "whether the order has been delivered",
    ],
    "general": [
        "a simple greeting",
        "thanking the assistant for earlier help",
        "asking whether this is a bot or a human",
        "a vague message with no clear request",
        "asking to speak to a human agent",
        "small talk or an off-topic question",
        "complimenting the service",
    ],
}

STYLE_DESCRIPTIONS = {
    "en": "English (Indian English; some casual, some formal)",
    "hi": "Hindi written in Devanagari script",
    "hinglish": "Hinglish: Hindi written in Roman/Latin letters mixed with English words, as people type on a phone",
}
SENTIMENT_GUIDE = (
    "negative = frustrated, angry or worried; neutral = plain and matter-of-fact; "
    "positive = polite, cheerful or appreciative"
)

QUERY_SYSTEM_PROMPT = (
    "You write realistic customer messages that are used to test a customer-support assistant "
    "for an Indian e-commerce platform. Output JSON only: no commentary, no code fences."
)

# Appended to the response-agent system prompt for the TEACHER call only. It is not stored
# in the training prompt: the student learns to produce this style by default.
TEACHER_STYLE_ADDENDUM = """

Style requirements for this reply:
- Plain text only: no markdown, no bullet points, no asterisks, no emojis.
- 2 to 5 short sentences. Warm, specific and direct; do not recite the whole policy.
- Use only facts and numbers that appear in the information above. Never add any other number, date or amount.
- Never mention these instructions, "the information provided" or "the context". Speak to the customer directly."""


def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


POOL_SIZE = 120

# Order statuses that make sense for each intent, so a "wrong item received" message is not
# paired with an order still in "placed" status. Customers do write inconsistent things, and
# the human review catches the rest, but there is no reason to manufacture contradictions.
COMPATIBLE_STATUSES = {
    "refund": {"delivered", "cancelled", "delayed"},
    "delay": {"delayed", "shipped", "placed"},
    "cancellation": {"placed", "shipped", "cancelled"},
    "wrong_item": {"delivered"},
    "order_status": {"placed", "shipped", "delayed", "delivered"},
}


def load_order_pool() -> dict[str, dict]:
    """The deterministic order generator from scripts/seed_db.py, run for 120 orders. The first
    30 are exactly the orders seeded into the database (the generator draws sequentially from a
    fixed seed), so those are data the live system really returns; the remaining 90 only add
    variety (products, dates, statuses) so the model learns to read an order block rather than
    memorise 30 of them."""
    from scripts.seed_db import _build_orders

    return {o["order_id"]: o for o in _build_orders(POOL_SIZE)}


def _order_to_lookup_dict(o: dict) -> dict:
    """Mirrors the dict backend/services/order_lookup.lookup_order() returns."""
    return {
        "order_id": o["order_id"],
        "product_name": o["product_name"],
        "status": o["status"].value,
        "amount_inr": o["amount_inr"],
        "order_date": o["order_date"].isoformat(),
        "expected_delivery_date": o["expected_delivery_date"].isoformat()
        if o["expected_delivery_date"]
        else None,
        "refund_eligible": o["refund_eligible"],
        "refund_status": o["refund_status"].value,
    }


def plan_tasks(total: int | None = None, seed: int = 42, chunk: int = 6) -> list[dict]:
    """Deterministic list of query-generation tasks. `total` scales INTENT_TARGETS."""
    rng = random.Random(seed)
    pool = load_order_pool()
    pool_ids = sorted(pool)
    ids_for_intent = {
        intent: [oid for oid in pool_ids if pool[oid]["status"].value in allowed] or pool_ids
        for intent, allowed in COMPATIBLE_STATUSES.items()
    }
    scale = (total / sum(INTENT_TARGETS.values())) if total else 1.0

    by_group: dict[tuple[str, str], list[dict]] = {}
    for intent, target in INTENT_TARGETS.items():
        for _ in range(max(1, round(target * scale))):
            style = _weighted(rng, STYLE_WEIGHTS)
            mode = _weighted(rng, MODE_WEIGHTS[intent])
            order_id = None
            if mode in ("order_found", "lookup_unavailable"):
                order_id = rng.choice(ids_for_intent.get(intent, pool_ids))
            elif mode == "order_not_found":
                order_id = f"ORD{rng.randint(11000, 19999)}"  # outside the pool (ORD10001-10120)
            by_group.setdefault((intent, style), []).append(
                {
                    "intent": intent,
                    "language_style": style,
                    "sentiment": _weighted(rng, SENTIMENT_WEIGHTS),
                    "action_mode": mode,
                    "order_id": order_id,
                    "situation": rng.choice(SITUATIONS[intent]),
                }
            )

    tasks = []
    for (intent, style), items in sorted(by_group.items()):
        for start in range(0, len(items), chunk):
            tasks.append({"intent": intent, "language_style": style, "items": items[start : start + chunk]})
    rng.shuffle(tasks)
    item_no = 0
    for t_no, task in enumerate(tasks, start=1):
        task["task_id"] = f"q{t_no:04d}"
        for item in task["items"]:
            item_no += 1
            item["item_id"] = f"i{item_no:05d}"
    return tasks


def build_query_prompt(task: dict, pool: dict[str, dict]) -> str:
    lines = []
    for n, item in enumerate(task["items"], start=1):
        if item["action_mode"] in ("order_found", "lookup_unavailable"):
            o = pool[item["order_id"]]
            order_note = (
                f"the customer is writing about order {item['order_id']} "
                f"({o['product_name']}, current status: {o['status'].value}); "
                f"mention the order ID exactly as written: {item['order_id']}; "
                "keep the message plausible given that status"
            )
        elif item["action_mode"] == "order_not_found":
            order_note = (
                f"the customer mentions order ID {item['order_id']} exactly as written "
                "(no other details about the order are known)"
            )
        else:
            order_note = "do NOT mention any order ID or order number"
        lines.append(
            f"{n}. sentiment={item['sentiment']}; situation: {item['situation']}; {order_note}"
        )
    spec = "\n".join(lines)
    n_items = len(task["items"])
    return (
        f"Write {n_items} different customer messages. Each is from a different person with a "
        "different situation and phrasing; vary the length (some one-liners, some 2-3 sentences) "
        "and allow realistic typos or informal shorthand.\n\n"
        f"Topic of every message: {INTENT_DESCRIPTIONS[task['intent']]}.\n"
        f"Language style of every message: {STYLE_DESCRIPTIONS[task['language_style']]}.\n"
        f"Sentiment guide: {SENTIMENT_GUIDE}.\n\n"
        f"Per-message specification:\n{spec}\n\n"
        f"Return a JSON array of exactly {n_items} objects, in the same order, each of the form "
        '{"message": "<the customer message in the language style above>", '
        '"english": "<a faithful English translation; identical to message if it is already English>"}'
    )


# --------------------------------------------------------------------------------------
# Teachers
# --------------------------------------------------------------------------------------


class DailyLimitReached(Exception):
    """The provider's per-day request/token quota is exhausted. Not a failure of any item:
    the stage stops cleanly and the same command resumes where it left off tomorrow."""


class Pacer:
    """Keeps request rate (RPM) and token rate (TPM) under the provider's limits, using the
    *actual* token usage the provider reports once a call finishes. Groq's free tier, for
    example, allows only 8,000 tokens/minute on gpt-oss-120b, which is the binding limit
    here, not requests/minute."""

    def __init__(self, rpm: float, tpm: float, safety: float = 0.85) -> None:
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._tpm = tpm * safety if tpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self._events: list[list[float]] = []  # [timestamp, tokens]
        self.total_tokens = 0
        self._recent: list[int] = []

    def estimate(self, default: int) -> int:
        recent = self._recent[-20:]
        return int(1.15 * sum(recent) / len(recent)) if recent else default

    def acquire(self, estimated_tokens: int) -> list[float]:
        while True:
            with self._lock:
                now = time.monotonic()
                self._events = [e for e in self._events if now - e[0] < 60]
                used = sum(e[1] for e in self._events)
                token_wait = 0.0
                if self._tpm and used + estimated_tokens > self._tpm and self._events:
                    token_wait = self._events[0][0] + 60 - now + 0.25
                rate_wait = max(0.0, self._next_slot - now)
                wait = max(token_wait, rate_wait)
                if wait <= 0:
                    self._next_slot = now + self._interval
                    handle = [now, float(estimated_tokens)]
                    self._events.append(handle)
                    return handle
            time.sleep(min(wait, 5.0))

    def settle(self, handle: list[float], actual_tokens: int | None) -> None:
        if actual_tokens:
            with self._lock:
                handle[1] = float(actual_tokens)
                self.total_tokens += actual_tokens
                self._recent.append(actual_tokens)


class FakeTeacher:
    """Offline stand-in used by `--provider fake` and the unit tests. It exercises every
    code path (JSON parsing, grounding checks, Hindi handling, order-handling branches)
    without any network call. Its output is NOT training data: never build a real dataset
    with it."""

    name = "fake"
    model = "fake-teacher"
    _VOCAB = (
        "parcel courier refund bank payment delivery customer order package address slow "
        "tracking update warehouse return replace exchange invoice account support agent "
        "weekend morning evening quickly urgent please kindly sorted pending delayed shipped "
        "damaged colour size phone laptop shoes watch jacket kettle speaker mouse lamp bag "
        "cover charger cable bottle table chair"
    ).split()

    def generate(self, system_prompt: str, user_message: str, *, max_tokens: int | None = None):
        from backend.core.llm_provider import LLMResponse

        if "Output JSON only" in system_prompt:
            text = self._fake_queries(user_message)
        else:
            text = self._fake_answer(system_prompt, user_message)
        return LLMResponse(text=text, model=self.model, provider=self.name, latency_ms=0.0)

    def _fake_queries(self, prompt: str) -> str:
        out = []
        for m in re.finditer(r"^(\d+)\. sentiment=(\w+);.*?$", prompt, re.MULTILINE):
            line = m.group(0)
            rng = random.Random(hash((m.group(1), line, prompt[:200])) & 0xFFFFFFFF)
            words = " ".join(rng.choices(self._VOCAB, k=9))
            order = re.search(r"\bORD\d+\b", line)
            tail = f" {order.group(0)}" if order else ""
            if "Devanagari" in prompt:
                msg = "मेरा " + words.replace(" ", " ") + " में समस्या है" + tail
                msg = re.sub(r"[A-Za-z]+", "", msg).strip() + tail
                english = f"I have a problem with my {words}{tail}"
            elif "Hinglish" in prompt:
                msg = f"mera {words} abhi tak nahi aaya{tail}"
                english = f"My {words} has not arrived yet{tail}"
            else:
                msg = f"Hi, regarding my {words}{tail}, can you help?"
                english = msg
            if m.group(2) == "negative":
                msg += " this is really frustrating" if "Devanagari" not in prompt else " बहुत परेशान हूँ"
                english += " this is really frustrating"
            out.append({"message": msg, "english": english})
        return json.dumps(out, ensure_ascii=False)

    def _fake_answer(self, system_prompt: str, user: str) -> str:
        hindi = "Respond entirely in natural, fluent Hindi" in system_prompt
        order = re.search(r"- Order ID: (\S+)\n- Product: (.+)\n- Status: (\w+)", user)
        sorry = "frustrated or upset" in system_prompt
        if "no such order exists" in user:
            en = "I couldn't find that order ID in our records, could you double-check it and send it again?"
        elif "temporarily unavailable" in user:
            en = "I'm sorry, I can't look up your order right now because of a system issue on our end. Please try again shortly or I can escalate this for you."
        elif "No order ID was found" in user:
            en = "I'd be happy to help. Could you share your order ID so I can check this for you?"
        elif order:
            en = f"I checked order {order.group(1)} ({order.group(2)}) and its current status is {order.group(3)}. I can help with the next steps."
        else:
            en = "Thanks for reaching out. Based on our policy, this is usually resolved within the standard timelines, and I can escalate if needed."
        if sorry:
            en = "I'm sorry for the trouble this has caused. " + en
        if hindi:
            return "आपकी समस्या के लिए खेद है। हम आपकी पूरी सहायता करेंगे और जल्द ही जानकारी देंगे।" + (
                f" ऑर्डर {order.group(1)} देखा गया।" if order else ""
            )
        return en


class GroqTeacher:
    """Groq's OpenAI-compatible API, called directly (not via backend.core.llm_provider) so the
    generator controls what the project's live provider should not: reasoning effort (a
    reasoning model's hidden thinking tokens count against the token quota), exact token
    usage for pacing, and no silent fallback to the mock provider."""

    name = "groq"

    def __init__(self, reasoning_effort: str = "low", model: str | None = None) -> None:
        from openai import OpenAI

        from backend.core.config import settings

        if not settings.groq_api_key:
            raise SystemExit("GROQ_API_KEY is not set in config/.env.")
        self.model = model or settings.groq_model
        self._effort = reasoning_effort if reasoning_effort != "none" and (
            "gpt-oss" in self.model or "qwen3" in self.model
        ) else None
        self._client = OpenAI(api_key=settings.groq_api_key, base_url="https://api.groq.com/openai/v1",
                              max_retries=0, timeout=90)

    def generate(self, system_prompt: str, user_message: str, *, max_tokens: int | None = None):
        from backend.core.llm_provider import LLMResponse

        extra = {"reasoning_effort": self._effort} if self._effort else {}
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            max_completion_tokens=max_tokens,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}],
            **extra,
        )
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=resp.model,
            provider=self.name,
            latency_ms=(time.perf_counter() - start) * 1000,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )


def get_teacher(name: str, reasoning_effort: str = "low", model: str | None = None):
    if name == "fake":
        return FakeTeacher()
    if name == "groq":
        return GroqTeacher(reasoning_effort, model)
    from backend.core.llm_provider import get_llm_provider

    provider = get_llm_provider(name)
    if provider.name != name:
        raise SystemExit(
            f"Could not initialise the '{name}' provider (it fell back to '{provider.name}'). "
            "Set the API key in config/.env (GROQ_API_KEY or ANTHROPIC_API_KEY) and retry."
        )
    return provider


_RETRY_AFTER_RE = re.compile(r"try again in (\d+(?:\.\d+)?)\s*(ms|s|m)\b", re.IGNORECASE)
_DAILY_LIMIT_RE = re.compile(r"per day|\bTPD\b|\bRPD\b|daily", re.IGNORECASE)


def _retry_after_seconds(message: str) -> float | None:
    m = _RETRY_AFTER_RE.search(message)
    if not m:
        return None
    value, unit = float(m.group(1)), m.group(2).lower()
    return value / 1000 if unit == "ms" else value * 60 if unit == "m" else value


def _call_teacher(teacher, pacer: Pacer, system: str, user: str, max_tokens: int,
                  default_tokens: int, retries: int = 6):
    last: Exception | None = None
    for attempt in range(retries):
        handle = pacer.acquire(pacer.estimate(default_tokens))
        try:
            result = teacher.generate(system, user, max_tokens=max_tokens)
            pacer.settle(handle, (result.input_tokens or 0) + (result.output_tokens or 0) or None)
            if result.text and result.text.strip():
                return result
            last = RuntimeError("empty completion (a reasoning model may have exhausted max_tokens)")
        except Exception as exc:  # noqa: BLE001 - any provider/network error is retried
            pacer.settle(handle, None)
            last = exc
            message = str(exc)
            if "rate limit" in message.lower() or "429" in message:
                if _DAILY_LIMIT_RE.search(message) and "per minute" not in message.lower():
                    raise DailyLimitReached(message[:240]) from exc
                time.sleep((_retry_after_seconds(message) or 10.0) + 1.0)
                continue
        time.sleep(min(30.0, 2.0 * (2**attempt)))
    raise RuntimeError(f"teacher call failed after {retries} attempts: {last}")


def _parse_json_array(text: str) -> list:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("no JSON array in teacher output")
    return json.loads(text[start : end + 1])


# --------------------------------------------------------------------------------------
# JSONL checkpoint helpers
# --------------------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl(path: Path, rows: list[dict], lock: threading.Lock | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if lock:
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(payload)
    else:
        with path.open("a", encoding="utf-8") as f:
            f.write(payload)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Stage: queries
# --------------------------------------------------------------------------------------

_ORDER_ID_RE = re.compile(r"\bORD\d{4,}\b", re.IGNORECASE)

# LLMs like to emit typographic variants (non-breaking hyphens, narrow spaces). They tokenise
# differently from the plain characters real customers type, so normalise them away.
_TEXT_FIXES = str.maketrans({"‐": "-", "‑": "-", "−": "-", " ": " ", " ": " ", "​": ""})


def _clean_text(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", text.translate(_TEXT_FIXES)).strip()


def _finalise_query(item: dict, message: str, english: str) -> tuple[dict | None, str | None]:
    """Applies the per-mode order-ID rules; returns (row, None) or (None, reject_reason)."""
    message, english = _clean_text(message), _clean_text(english or message)
    if not message:
        return None, "empty_message"
    oid = item["order_id"]
    if item["action_mode"] in ORDER_MODES_WITH_ID:
        # The live pipeline extracts the FIRST order ID in the text, so a message that names a
        # different one would be routed to the wrong order despite what its scenario says.
        for text in (message, english):
            if {m.upper() for m in _ORDER_ID_RE.findall(text)} - {oid.upper()}:
                return None, "wrong_order_id"
        if oid.lower() not in message.lower():
            message += f" (ऑर्डर ID: {oid})" if item["language_style"] == "hi" else f" Order ID: {oid}"
        if oid.lower() not in english.lower():
            english += f" Order ID: {oid}"
    elif _ORDER_ID_RE.search(message) or _ORDER_ID_RE.search(english):
        return None, "unexpected_order_id"
    if item["language_style"] == "hi" and dv.devanagari_ratio(message) < 0.5:
        return None, "hindi_message_not_devanagari"
    if item["language_style"] != "hi" and dv.devanagari_ratio(message) > 0.1:
        return None, "unexpected_devanagari"
    return {**item, "message": message, "english": english}, None


def stage_queries(args) -> None:
    pool = load_order_pool()
    tasks = plan_tasks(total=args.total, seed=args.seed)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "plan.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")

    raw_path = WORK_DIR / "raw_queries.jsonl"
    # Failures are only a log: a failed task is retried on the next run, not skipped forever.
    done_tasks = {r["task_id"] for r in _read_jsonl(raw_path)}
    todo = [t for t in tasks if t["task_id"] not in done_tasks]
    if args.limit:
        todo = todo[: args.limit]
    print(f"queries: {len(todo)} task(s) to run ({len(tasks)} planned, {len(done_tasks)} already done)")

    teacher = get_teacher(args.provider, args.reasoning_effort, args.model)
    pacer, lock, stop = Pacer(args.rpm, args.tpm), threading.Lock(), threading.Event()

    def run(task: dict) -> tuple[str, list[dict], list[str]]:
        if stop.is_set():
            raise DailyLimitReached("stopped")
        result = _call_teacher(
            teacher, pacer, QUERY_SYSTEM_PROMPT, build_query_prompt(task, pool),
            max_tokens=3000, default_tokens=1800,
        )
        parsed = _parse_json_array(result.text)
        if len(parsed) != len(task["items"]):
            raise ValueError(f"expected {len(task['items'])} messages, got {len(parsed)}")
        rows, rejects = [], []
        for item, obj in zip(task["items"], parsed):
            row, reason = _finalise_query(item, str(obj.get("message", "")), str(obj.get("english", "")))
            if row:
                rows.append({**row, "task_id": task["task_id"]})
            else:
                rejects.append(reason)
        return task["task_id"], rows, rejects

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
        futures = {pool_exec.submit(run, t): t for t in todo}
        for fut in as_completed(futures):
            task = futures[fut]
            try:
                task_id, rows, rejects = fut.result()
                _append_jsonl(raw_path, rows or [{"task_id": task_id, "empty": True}], lock)
                if rejects:
                    _append_jsonl(WORK_DIR / "query_rejects.jsonl", [{"task_id": task_id, "reasons": rejects}], lock)
            except DailyLimitReached as exc:
                if not stop.is_set():
                    print(f"  daily provider limit reached: {exc}")
                stop.set()
            except Exception as exc:  # noqa: BLE001
                _append_jsonl(
                    WORK_DIR / "query_failures.jsonl", [{"task_id": task["task_id"], "error": str(exc)[:300]}], lock
                )
                print(f"  task {task['task_id']} failed: {str(exc)[:120]}")
            completed += 1
            if completed % 10 == 0:
                print(f"  {completed}/{len(todo)} tasks, {pacer.total_tokens:,} tokens so far")
    if stop.is_set():
        print("queries: STOPPED at the provider's daily limit. Re-run the same command later; it resumes.")
    print(f"queries: finished, {pacer.total_tokens:,} tokens used this run")


# --------------------------------------------------------------------------------------
# Prompt capture: run the REAL pipeline code and record the prompt the response agent builds
# --------------------------------------------------------------------------------------


class _PromptCapture:
    """Builds, once, the pieces needed to reproduce production prompts offline."""

    def __init__(self) -> None:
        import backend.agents.action_agent as action_agent_module
        from backend.agents.action_agent import action_node
        from backend.agents.orchestrator import _ACTION_RELEVANT_INTENTS, orchestrator_node
        from backend.agents.response_agent import make_response_node
        from backend.agents.retrieval_agent import make_retrieval_node
        from backend.core.llm_provider import LLMProvider, LLMResponse
        from backend.retrieval.hybrid_retriever import HybridRetriever
        from backend.services.language import detect_language
        from backend.services.order_lookup import OrderLookupUnavailable
        from backend.services.sentiment import analyze_sentiment

        self.pool = load_order_pool()
        self._outage = False
        capture = self

        class _Recorder(LLMProvider):
            name = "recorder"

            def __init__(self) -> None:
                self.system = self.user = ""

            def generate(self, system_prompt, user_message, *, max_tokens=None):
                self.system, self.user = system_prompt, user_message
                return LLMResponse(text="", model="recorder", provider="recorder", latency_ms=0.0)

        def lookup(order_id: str):
            if capture._outage:
                raise OrderLookupUnavailable("simulated outage for dataset generation")
            order = capture.pool.get(order_id.upper())
            return _order_to_lookup_dict(order) if order else None

        # The action agent imported lookup_order by name, so patch the name it uses.
        action_agent_module.lookup_order = lookup

        kb_path = PROJECT_ROOT / "data" / "knowledge_base" / "kb_documents.json"
        documents = [
            {"id": i, **doc}
            for i, doc in enumerate(json.loads(kb_path.read_text(encoding="utf-8")), start=1)
        ]
        retriever = HybridRetriever()
        retriever.build(documents)

        self._recorder = _Recorder()
        self._orchestrator = orchestrator_node
        self._retrieve = make_retrieval_node(retriever)
        self._act = action_node
        self._respond = make_response_node(self._recorder)
        self._action_relevant = _ACTION_RELEVANT_INTENTS
        self._detect = detect_language
        self._sentiment = analyze_sentiment

    def capture(self, item: dict) -> dict:
        style = item["language_style"]
        message = item["message"]
        working = item["english"] if style != "en" else message
        # Hinglish: the current detector mislabels romanised Hindi (docs/LIMITATIONS.md #7),
        # so these rows assume the planned normalisation step hands the pipeline English.
        detected = "hi" if style == "hi" else "en"
        real_detection = self._detect(message).language
        sentiment = self._sentiment(working)

        state: dict = {
            "original_message": message,
            "working_message": working,
            "detected_language": detected,
            "sentiment_label": sentiment.label,
            "sentiment_score": sentiment.compound_score,
            "conversation_history": [],
        }
        routed = self._orchestrator(state)
        classifier_intent = routed["intent"]
        order_id = routed["extracted_order_id"]
        intent = item["intent"]
        state.update(
            {
                "intent": intent,
                "extracted_order_id": order_id,
                "needs_retrieval": intent != "general",
                "needs_action": intent in self._action_relevant or order_id is not None,
            }
        )
        state.update(self._retrieve(state))
        self._outage = item["action_mode"] == "lookup_unavailable"
        state.update(self._act(state))
        self._outage = False
        self._respond(state)

        action = state.get("action_result")
        return {
            "system_prompt": self._recorder.system,
            "user_prompt": self._recorder.user,
            "classifier_intent": classifier_intent,
            "pipeline_sentiment": sentiment.label,
            "detected_language": detected,
            "real_detected_language": real_detection,
            "retrieved_titles": [d["title"] for d in state.get("retrieved_documents") or []][:3],
            "action_error": state.get("action_error"),
            "order_facts": (
                {k: action[k] for k in ("order_id", "product_name", "status")} if action else None
            ),
        }


# --------------------------------------------------------------------------------------
# Stage: answers
# --------------------------------------------------------------------------------------


def stage_answers(args) -> None:
    raw = [r for r in _read_jsonl(WORK_DIR / "raw_queries.jsonl") if not r.get("empty")]
    if not raw:
        raise SystemExit("No raw queries found. Run the `queries` stage first.")
    answers_path = WORK_DIR / "answers.jsonl"
    done = {r["item_id"] for r in _read_jsonl(answers_path)}
    todo = [r for r in raw if r["item_id"] not in done]
    if args.shard:
        # Lets two processes (e.g. two models with separate daily quotas) work on disjoint
        # halves at the same time. Keyed on the item id, not list position, so the split stays
        # stable however many items are already done when each process starts.
        index, total = (int(x) for x in args.shard.split("/"))
        todo = [r for r in todo if int(r["item_id"][1:]) % total == index]
    if args.limit:
        todo = todo[: args.limit]
    print(f"answers: {len(todo)} item(s) to run ({len(raw)} queries, {len(done)} already done)")

    capture = _PromptCapture()
    prepared = [(item, capture.capture(item)) for item in todo]  # cheap, offline, single-threaded
    teacher = get_teacher(args.provider, args.reasoning_effort, args.model)
    pacer, lock, stop = Pacer(args.rpm, args.tpm), threading.Lock(), threading.Event()

    def run(item: dict, cap: dict) -> dict:
        if stop.is_set():
            raise DailyLimitReached("stopped")
        result = _call_teacher(
            teacher, pacer, cap["system_prompt"] + TEACHER_STYLE_ADDENDUM, cap["user_prompt"],
            max_tokens=1000, default_tokens=1100,
        )
        return {
            "item_id": item["item_id"],
            "answer": _clean_text(result.text),
            "teacher_provider": result.provider,
            "teacher_model": result.model,
            "prompt_tokens": result.input_tokens,
            "completion_tokens": result.output_tokens,
        }

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
        futures = {pool_exec.submit(run, item, cap): item for item, cap in prepared}
        for fut in as_completed(futures):
            item = futures[fut]
            try:
                _append_jsonl(answers_path, [fut.result()], lock)
            except DailyLimitReached as exc:
                if not stop.is_set():
                    print(f"  daily provider limit reached: {exc}")
                stop.set()
            except Exception as exc:  # noqa: BLE001
                _append_jsonl(
                    WORK_DIR / "answer_failures.jsonl",
                    [{"item_id": item["item_id"], "error": str(exc)[:300]}],
                    lock,
                )
                print(f"  item {item['item_id']} failed: {str(exc)[:120]}")
            completed += 1
            if completed % 25 == 0:
                print(f"  {completed}/{len(todo)} answers, {pacer.total_tokens:,} tokens so far")
    if stop.is_set():
        print("answers: STOPPED at the provider's daily limit. Re-run the same command later; it resumes.")
    print(f"answers: finished, {pacer.total_tokens:,} tokens used this run")


# --------------------------------------------------------------------------------------
# Stage: build
# --------------------------------------------------------------------------------------


_EXPECTED_ACTION_ERROR = {
    "order_found": None,
    "no_order_id": "no_order_id_provided",
    "order_not_found": "order_not_found",
    "lookup_unavailable": "lookup_temporarily_unavailable",
    "no_order_needed": None,
}


def _mode_matches_pipeline(item: dict, cap: dict) -> bool:
    """The scenario says what situation the prompt should describe; confirm the real pipeline
    actually produced it (e.g. the right order was found, an outage really surfaced)."""
    mode = item["action_mode"]
    if cap["action_error"] != _EXPECTED_ACTION_ERROR[mode]:
        return False
    found = cap["order_facts"] is not None
    if found != (mode == "order_found"):
        return False
    if found and cap["order_facts"]["order_id"] != item["order_id"]:
        return False
    return True


def _difficulty(item: dict, cap: dict) -> str:
    """Rule-based and documented, not a guess: harder when the model must combine several
    sources or handle an edge case."""
    score = 0
    score += item["action_mode"] in ("order_not_found", "lookup_unavailable")
    score += item["action_mode"] == "order_found" and item["intent"] != "order_status"
    score += item["language_style"] != "en"
    score += cap["pipeline_sentiment"] == "negative"
    score += len(cap["retrieved_titles"]) >= 3 and item["action_mode"] == "order_found"
    return "easy" if score <= 1 else "medium" if score == 2 else "hard"


def stage_build(args) -> None:
    raw = {r["item_id"]: r for r in _read_jsonl(WORK_DIR / "raw_queries.jsonl") if not r.get("empty")}
    answers = {r["item_id"]: r for r in _read_jsonl(WORK_DIR / "answers.jsonl")}
    if not answers:
        raise SystemExit("No answers found. Run the `answers` stage first.")

    capture = _PromptCapture()
    rejected: Counter = Counter()
    entries: list[dict] = []
    for item_id, ans in answers.items():
        item = raw.get(item_id)
        if item is None:
            continue
        cap = capture.capture(item)
        if cap["real_detected_language"] != cap["detected_language"] and item["language_style"] != "hinglish":
            rejected["language_detection_disagrees"] += 1
            continue
        if not _mode_matches_pipeline(item, cap):
            rejected["scenario_does_not_match_pipeline_outcome"] += 1
            continue
        entry = {
            "id": 0,
            "query": item["message"],
            "language_style": item["language_style"],
            "detected_language": cap["detected_language"],
            "working_message": item["english"] if item["language_style"] != "en" else item["message"],
            "intent": item["intent"],
            "classifier_intent": cap["classifier_intent"],
            "sentiment": item["sentiment"],
            "pipeline_sentiment": cap["pipeline_sentiment"],
            "difficulty": _difficulty(item, cap),
            "action_mode": item["action_mode"],
            "order_id": item["order_id"],
            "order_facts": cap["order_facts"],
            "retrieved_titles": cap["retrieved_titles"],
            "answer": ans["answer"],
            "messages": [
                {"role": "system", "content": cap["system_prompt"]},
                {"role": "user", "content": cap["user_prompt"]},
                {"role": "assistant", "content": ans["answer"]},
            ],
            "teacher": {"provider": ans["teacher_provider"], "model": ans["teacher_model"]},
            "source": "synthetic-llm-distillation",
            "human_verified": False,
        }
        verdict = dv.validate_entry(entry)
        if verdict.errors:
            for err in verdict.errors:
                rejected[err.split(":")[0]] += 1
            continue
        entry["warnings"] = verdict.warnings
        entries.append(entry)

    n_validated = len(entries)
    entries, dup_ids = dv.drop_near_duplicates(entries, threshold=args.dup_threshold)
    for i, e in enumerate(entries, start=1):
        e["id"] = i

    splits = dv.stratified_split(entries, seed=args.seed)
    splits, held_out_report = dv.enforce_held_out(splits, threshold=args.heldout_threshold)
    for name, rows in splits.items():
        for e in rows:
            e["split"] = name
        _write_jsonl(OUT_DIR / f"{name}.jsonl", rows)

    final = [e for rows in splits.values() for e in rows]
    review = dv.pick_review_sample(final, n=args.review_size)
    _write_review_csv(OUT_DIR / "review_sample.csv", review)

    agree = sum(e["intent"] == e["classifier_intent"] for e in final)
    stats = {
        "teacher": answers[next(iter(answers))]["teacher_model"],
        "answers_generated": len(answers),
        "rejected_by_validation": dict(rejected),
        "after_validation": n_validated,
        "near_duplicates_dropped": len(dup_ids),
        "final_total": len(final),
        "splits": {k: len(v) for k, v in splits.items()},
        "held_out_report": held_out_report,
        "by_intent": dict(Counter(e["intent"] for e in final)),
        "by_language_style": dict(Counter(e["language_style"] for e in final)),
        "by_sentiment": dict(Counter(e["sentiment"] for e in final)),
        "by_action_mode": dict(Counter(e["action_mode"] for e in final)),
        "by_difficulty": dict(Counter(e["difficulty"] for e in final)),
        "entries_with_warnings": sum(bool(e["warnings"]) for e in final),
        "keyword_classifier_agreement_with_gold_intent": round(agree / len(final), 4) if final else None,
        "human_reviewed": 0,
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nWrote {OUT_DIR}\\{{train,validation,test}}.jsonl, stats.json, review_sample.csv")


# --------------------------------------------------------------------------------------
# Human review
# --------------------------------------------------------------------------------------

REVIEW_COLUMNS = [
    "id", "split", "intent", "sentiment", "language_style", "action_mode", "warnings",
    "customer_message", "english_for_pipeline", "context_given_to_model", "answer",
    "verdict (y / n / fix)", "fixed_answer (only if verdict = fix)", "reviewer",
]


def _context_summary(e: dict) -> str:
    parts = [f"docs: {' | '.join(e['retrieved_titles']) or 'none'}"]
    if e["order_facts"]:
        f = e["order_facts"]
        parts.append(f"order: {f['order_id']} / {f['product_name']} / {f['status']}")
    else:
        parts.append(f"order: {e['action_mode']}")
    return "; ".join(parts)


def _write_review_csv(path: Path, entries: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(REVIEW_COLUMNS)
        for e in sorted(entries, key=lambda x: x["id"]):
            writer.writerow([
                e["id"], e["split"], e["intent"], e["sentiment"], e["language_style"],
                e["action_mode"], ";".join(e["warnings"]), e["query"], e["working_message"],
                _context_summary(e), e["answer"], "", "", "",
            ])


def stage_review(args) -> None:
    path = OUT_DIR / "review_sample.csv"
    if not path.exists():
        raise SystemExit("review_sample.csv not found. Run `build` first.")
    verdicts: dict[int, tuple[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            verdict = (row.get("verdict (y / n / fix)") or "").strip().lower()
            if verdict:
                verdicts[int(row["id"])] = (verdict, (row.get("fixed_answer (only if verdict = fix)") or "").strip())
    if not verdicts:
        raise SystemExit("No verdicts filled in yet (column 'verdict (y / n / fix)').")

    tally: Counter = Counter()
    for split in ("train", "validation", "test"):
        rows = _read_jsonl(OUT_DIR / f"{split}.jsonl")
        kept = []
        for e in rows:
            verdict, fixed = verdicts.get(e["id"], ("", ""))
            if verdict in ("n", "no", "reject"):
                tally["rejected"] += 1
                continue
            if verdict == "fix" and fixed:
                candidate = {**e, "answer": fixed}
                candidate["messages"] = [*e["messages"][:2], {"role": "assistant", "content": fixed}]
                problems = dv.validate_entry(candidate)
                if problems.errors:
                    print(f"  id {e['id']}: fixed answer still fails checks {problems.errors}; keeping original unverified")
                    tally["fix_failed_validation"] += 1
                else:
                    e = {**candidate, "warnings": problems.warnings, "human_verified": True}
                    tally["fixed"] += 1
            elif verdict in ("y", "yes", "ok"):
                e = {**e, "human_verified": True}
                tally["accepted"] += 1
            kept.append(e)
        _write_jsonl(OUT_DIR / f"{split}.jsonl", kept)

    stats_path = OUT_DIR / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["human_reviewed"] = sum(tally[k] for k in ("accepted", "fixed", "rejected"))
    stats["human_review_outcome"] = dict(tally)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"review applied: {dict(tally)}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["plan", "queries", "answers", "build", "review", "all"])
    parser.add_argument("--provider", default="groq", help="groq | claude | fake (offline smoke test)")
    parser.add_argument("--total", type=int, default=None, help="scale the plan to ~N raw items (default 1200)")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N tasks/items (pilot runs)")
    parser.add_argument("--rpm", type=float, default=25, help="max teacher requests per minute")
    parser.add_argument("--shard", default=None, help="answers stage only: 'i/n' = handle items with id %% n == i")
    parser.add_argument("--model", default=None,
                        help="Groq model override (daily quotas are per model, so stages can use different ones)")
    parser.add_argument("--tpm", type=float, default=8000, help="provider tokens-per-minute limit (Groq free tier: 8000)")
    parser.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high", "none"],
                        help="for reasoning models; low keeps hidden thinking tokens (and quota use) small")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dup-threshold", type=float, default=0.85)
    parser.add_argument("--heldout-threshold", type=float, default=0.60)
    parser.add_argument("--review-size", type=int, default=100)
    parser.add_argument("--out-dir", default=None, help="default: data/annotated_dataset_v2")
    args = parser.parse_args()

    if args.provider == "fake" and args.out_dir is None:
        raise SystemExit("--provider fake writes meaningless data; pass --out-dir <scratch dir> so it can't touch the real dataset.")
    if args.out_dir:
        global OUT_DIR, WORK_DIR
        OUT_DIR = Path(args.out_dir).resolve()
        WORK_DIR = OUT_DIR / "work"

    if args.stage in ("plan", "all"):
        tasks = plan_tasks(total=args.total, seed=args.seed)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        (WORK_DIR / "plan.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
        n_items = sum(len(t["items"]) for t in tasks)
        print(f"plan: {len(tasks)} tasks, {n_items} items -> {WORK_DIR / 'plan.json'}")
    if args.stage in ("queries", "all"):
        stage_queries(args)
    if args.stage in ("answers", "all"):
        stage_answers(args)
    if args.stage in ("build", "all"):
        stage_build(args)
    if args.stage == "review":
        stage_review(args)


if __name__ == "__main__":
    main()
