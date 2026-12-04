"""
Language detection (report FR-3).

Two distinct, empirically-verified langdetect failure modes are handled here, not just
assumed (see docs/LIMITATIONS.md for both):

  1. Low-confidence detection on romanized "Hinglish" text (e.g. "Mera package delay ho
     gaya hai" -> Swahili at 57% confidence). Caught by the MIN_CONFIDENCE threshold below.

  2. CONFIDENTLY WRONG detection on short ASCII/Latin-script English text - a more
     dangerous failure mode because a confidence threshold alone doesn't catch it. Verified:
     "cancel my order" detects as Spanish at 99.99% confidence. Since this system's scope is
     explicitly English and Hindi only (report FR-2), and Hindi is never ASCII-only
     (Devanagari script), any ASCII-dominant text detected as something other than English
     is treated as a misdetection and overridden to English - not a guess, a scope-informed
     correction.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from langdetect import DetectorFactory, LangDetectException, detect_langs

from backend.core.logging import get_logger

logger = get_logger(__name__)

DetectorFactory.seed = 42  # deterministic results across runs

MIN_CONFIDENCE = 0.7
_ASCII_RE = re.compile(r"^[\x00-\x7F\s]*$")


@dataclass
class LanguageDetectionResult:
    language: str
    confidence: float
    reliable: bool


def detect_language(text: str) -> LanguageDetectionResult:
    try:
        candidates = detect_langs(text)
    except LangDetectException:
        # e.g. text too short or contains no detectable linguistic content
        return LanguageDetectionResult(language="en", confidence=0.0, reliable=False)

    top = candidates[0]

    if top.lang not in ("en", "hi") and _ASCII_RE.match(text):
        logger.info(
            "language_detection_overridden_to_english",
            raw_detected=top.lang,
            raw_confidence=round(top.prob, 3),
            reason="ascii_text_outside_supported_language_scope",
        )
        return LanguageDetectionResult(language="en", confidence=top.prob, reliable=False)

    reliable = top.prob >= MIN_CONFIDENCE

    if not reliable:
        logger.info(
            "language_detection_low_confidence",
            detected=top.lang,
            confidence=round(top.prob, 3),
            fallback="en",
        )
        return LanguageDetectionResult(language="en", confidence=top.prob, reliable=False)

    return LanguageDetectionResult(language=top.lang, confidence=top.prob, reliable=True)
