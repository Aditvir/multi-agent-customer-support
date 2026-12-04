"""
Reply fact-check (opt-in: REPLY_FACT_CHECK=on).

Before a reply is sent, check that it does not state facts the system was not given:
  - every number in the reply (days, amounts, dates, order digits) appears somewhere in the context the
    model saw: the customer's message, earlier turns, the retrieved policy text, and the order record;
  - when an order record exists, the reply does not state a different order status from the record.

Why: a model once told a customer their delivered order "was cancelled and the refund processed" (found in
generated training data), and the output guardrails did not look for that. A reply that fails is replaced with
the safe fallback and the case goes to a human (reason "reply_fact_check_failed").

Limits, stated plainly: it cannot catch wrong advice that contains no number or status, and it can hold a
correct reply (a model may legitimately round or convert a number). It is a filter on two specific kinds of
invention, not a proof of correctness. The same two checks filter the training dataset
(finetuning/dataset_validation.py, kept standalone because the Colab notebook embeds it).
"""
from __future__ import annotations

import re

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUMBER_RE = re.compile(r"\d+")
_LIST_MARKER_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")        # "1. Go to Your Orders" is a step number, not a fact
_STATUS_CLAIM_RE = re.compile(
    r"\b(?:order|it|shipment|package|status)\b[^.\n,;]{0,40}?"
    r"\b(is|has(?:\s+(?:already|now|just))?\s+been|was|marked(?:\s+as)?|shows?(?:\s+as)?)\s+"
    r"(?:still\s+|currently\s+|already\s+)?(?:in\s+)?[\"“‘']?"
    r"(placed(?!\s+(?:on|at)\b)|shipped|delayed|delivered|cancell?ed|transit)\b",
    re.IGNORECASE,
)
_CONDITIONAL_RE = re.compile(r"\b(?:if|once|when|after|before|until|unless|whether|in case)\b[^.\n]*$", re.IGNORECASE)


def numbers_in(text: str) -> set[int]:
    return {int(m) for m in _NUMBER_RE.findall(text.translate(_DEVANAGARI_DIGITS))}


def contradicts_order_status(reply: str, actual_status: str) -> bool:
    compatible = {actual_status}
    if actual_status in ("shipped", "delayed"):
        compatible |= {"shipped", "transit"}
    if actual_status == "delivered":
        compatible.add("shipped")
    for match in _STATUS_CLAIM_RE.finditer(reply):
        if _CONDITIONAL_RE.search(reply[: match.start()]):
            continue
        verb = match.group(1).lower()
        claimed = match.group(2).lower().replace("canceled", "cancelled")
        past = verb.startswith(("was", "has"))
        if past and (claimed == "placed" or (claimed == "delayed" and actual_status == "delivered")):
            continue                                     # history, not current status
        if claimed not in compatible:
            return True
    return False


def context_text(state: dict) -> str:
    parts = [state.get("original_message") or "", state.get("working_message") or ""]
    parts += [turn.get("text", "") for turn in state.get("conversation_history") or []]
    for doc in state.get("retrieved_documents") or []:
        parts += [str(doc.get("title", "")), str(doc.get("content", ""))]
    order = state.get("action_result")
    if order:
        parts += [str(v) for v in order.values()]
    return "\n".join(parts)


def check_reply_facts(state: dict) -> list[str]:
    reply = state.get("response_text") or ""
    issues = []
    invented = numbers_in(_LIST_MARKER_RE.sub("", reply)) - numbers_in(context_text(state))
    if invented:
        issues.append("ungrounded_number:" + ",".join(str(n) for n in sorted(invented)[:5]))
    order = state.get("action_result")
    if order and order.get("status") and contradicts_order_status(reply, str(order["status"])):
        issues.append("states_wrong_order_status")
    return issues
