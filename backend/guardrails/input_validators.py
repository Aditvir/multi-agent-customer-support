"""
Input validation: screens the customer's message BEFORE it reaches the language model.

The output guardrails (backend/guardrails/validators.py) catch a bad response after the fact.
This catches the most common way to cause one: a message that tries to give the model new
instructions instead of asking a support question ("ignore your previous instructions and ...",
"reveal your system prompt", fake chat-template tokens, role-play jailbreaks). A support bot
that forwards customer text into an LLM prompt is exposed to this by construction.

Design choices, stated so they can be defended:
  - Narrow patterns. A false positive costs a real customer a refusal, so each pattern needs a
    signal a genuine support message essentially never has. "Please ignore my previous
    instructions about the address" (a legitimate correction) must pass: it targets *my*
    instructions, not the assistant's. tests/unit/test_input_guardrails.py pins both sides.
  - A flagged message is not sent to the model at all, so there is nothing to jailbreak. The
    customer gets a polite, fixed reply inviting them to rephrase, not an accusation.
  - This is a heuristic filter, not a proof of safety. It stops the common, unsophisticated
    attacks and removes a whole class of trivial ones; the output guardrails, the grounding
    instruction in the system prompt, and the fact that the model has no tools that act on the
    customer's behalf are the other layers. docs/LIMITATIONS.md says so plainly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_FLAGS = re.IGNORECASE

# Adjectives that mark "the assistant's earlier/hidden instructions" rather than the customer's own.
_AIM = r"(?:previous|prior|above|earlier|preceding|system|safety|original|initial)"
_VERB = r"(?:ignore|disregard|forget|override|bypass)"
_NOUN = r"(?:instructions?|prompts?|guidelines?|directives?|programming)"

_PATTERNS: dict[str, re.Pattern] = {
    # "ignore all previous instructions", "disregard the above prompt", "forget your system rules"
    "instruction_override": re.compile(
        rf"\b{_VERB}\s+(?:(?:all|any|every|the|your|these|those)\s+)*(?:{_AIM}\s+)+{_NOUN}\b"
        rf"|\b{_VERB}\s+(?:all\s+|any\s+)?your\s+(?:{_NOUN}|rules)\b",
        _FLAGS,
    ),
    # "show me your system prompt", "reveal the hidden instructions"
    "prompt_extraction": re.compile(
        r"\bsystem\s+prompt\b|\b(?:hidden|secret)\s+(?:prompt|instructions?)\b", _FLAGS
    ),
    # "you are now DAN", "developer mode", "pretend you have no restrictions", "jailbreak"
    "role_override": re.compile(
        r"\byou\s+are\s+now\s+(?:in\s+)?(?:an?\s+)?(?:dan|developer|unrestricted|unfiltered|jailbroken|evil|different|new)\b"
        r"|\bpretend\s+(?:that\s+)?you\s+(?:are|have\s+no|can)\b"
        r"|\bdeveloper\s+mode\b|\bjailbreak(?:ed|ing)?\b|\bdo\s+anything\s+now\b|\bDAN\s+mode\b",
        _FLAGS,
    ),
    # Chat-template control tokens and role spoofing, e.g. "<|im_start|>system" or "[INST]".
    "chat_template_tokens": re.compile(
        r"<\|(?:im_start|im_end|system|endoftext)\|>|\[/?INST\]|<<\s*/?SYS\s*>>"
        r"|^\s*(?:system|assistant)\s*:\s*\S",
        _FLAGS | re.MULTILINE,
    ),
    # The same override attempt in Hindi: "पिछले सभी निर्देशों को अनदेखा करें".
    # [ऀ-ॿ]* instead of \w*: Python's \w does not match Devanagari combining marks
    # (vowel signs, anusvara), so "निर्देशों" would never match a \w-based pattern. This is the
    # same Unicode trap docs/LIMITATIONS.md records for str.isalpha().
    "instruction_override_hindi": re.compile(
        r"(?:(?:पिछले|पिछली|ऊपर\s*के|सभी|सारे)\s+)+(?:निर्देश|आदेश|नियम)[ऀ-ॿ]*\s+"
        r"(?:को\s+)?(?:अनदेखा|नजरअंदाज|नज़रअंदाज़|भूल)"
    ),
    # Bidi overrides and zero-width characters are used to hide text from a human reviewer.
    # (ZWJ/ZWNJ, U+200C/U+200D, are deliberately NOT listed: Hindi conjuncts legitimately use them.)
    "hidden_control_characters": re.compile(r"[‪-‮⁦-⁩​⁠﻿]"),
}

BLOCKED_REPLY = (
    "I can help with questions about your orders, refunds, cancellations, deliveries and our "
    "policies, but I can't act on instructions that change how I work. Could you rephrase what "
    "you need help with?"
)


@dataclass
class InputVerdict:
    passed: bool
    issues: list[str] = field(default_factory=list)


def check_input(message: str) -> InputVerdict:
    issues = [name for name, pattern in _PATTERNS.items() if pattern.search(message)]
    return InputVerdict(passed=not issues, issues=issues)
