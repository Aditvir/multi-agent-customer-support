"""
Output validation (report: "Guardrails AI - Validation, Output Validation Rules").

We use hand-written validators instead of the Guardrails AI library itself - it's a
substantial dependency (its own DSL, its own LLM-based validators in many cases) that's
disproportionate to what a 6-day prototype needs to demonstrate the *pattern* of output
validation. The interface (`validate_response` -> pass/fail + reasons) is what matters
architecturally; swapping in real Guardrails AI `Guard` objects later means replacing the
body of this function, not any of its callers.

Checks performed, each independently toggleable in principle (see CHECKS below):
  - non-empty, not excessively long
  - doesn't leak the system prompt verbatim (a common LLM failure mode)
  - doesn't contain obvious PII-shaped strings (card numbers, SSN-shaped sequences) - a
    generic safety net, even though our own data doesn't include such fields today
  - doesn't contain a small set of clearly inappropriate phrases
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_RESPONSE_LENGTH = 2000

_CARD_NUMBER_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
_SSN_LIKE_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_BLOCKED_PHRASES = ["idiot", "shut up", "stupid customer"]  # illustrative, not exhaustive


_MIN_LEAKED_SENTENCE_CHARS = 40


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _leaks_system_prompt(text: str, system_prompt: str) -> bool:
    """True if the response contains the whole system prompt, or any single sentence of it
    (long enough to be distinctive) verbatim. Checking sentences, not only the whole prompt,
    matters: a model that is tricked into quoting its instructions rarely reproduces all of
    them, but one quoted sentence is already a leak."""
    haystack = _normalise(text)
    prompt = _normalise(system_prompt)
    if len(prompt) > _MIN_LEAKED_SENTENCE_CHARS and prompt in haystack:
        return True
    sentences = re.split(r"(?<=[.!?])\s+", prompt)
    return any(len(s) >= _MIN_LEAKED_SENTENCE_CHARS and s in haystack for s in sentences)


@dataclass
class ValidationResult:
    passed: bool
    issues: list[str] = field(default_factory=list)


def validate_response(text: str, system_prompt: str) -> ValidationResult:
    issues = []

    if not text or not text.strip():
        issues.append("empty_response")

    if len(text) > MAX_RESPONSE_LENGTH:
        issues.append("response_too_long")

    if system_prompt and _leaks_system_prompt(text, system_prompt):
        issues.append("system_prompt_leak")

    if _CARD_NUMBER_RE.search(text):
        issues.append("possible_card_number_leak")

    if _SSN_LIKE_RE.search(text):
        issues.append("possible_ssn_leak")

    lowered = text.lower()
    if any(phrase in lowered for phrase in _BLOCKED_PHRASES):
        issues.append("blocked_phrase")

    return ValidationResult(passed=len(issues) == 0, issues=issues)
