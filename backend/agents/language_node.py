"""
Input Processing Layer (report block diagram: "Language Detection, Translation, Sentiment
Analysis"). Runs first in the graph, before the orchestrator - every downstream node
operates on `working_message` (always English) rather than `original_message`.

Order matters here deliberately: translate before running sentiment, because VADER is
English-tuned (see backend/services/sentiment.py).
"""
from __future__ import annotations

from backend.agents.state import SupportState
from backend.core.logging import get_logger
from backend.services.language import detect_language
from backend.services.sentiment import analyze_sentiment
from backend.services.translation import get_translation_provider

logger = get_logger(__name__)


def language_processing_node(state: SupportState) -> dict:
    message = state["original_message"]

    detection = detect_language(message)

    if detection.language == "en":
        working_message = message
    else:
        translator = get_translation_provider()
        result = translator.translate(message, source_lang=detection.language, target_lang="en")
        working_message = result.text
        logger.info(
            "translated_to_english",
            source_language=detection.language,
            fully_covered=result.fully_covered,
        )

    sentiment = analyze_sentiment(working_message)

    logger.info(
        "language_processing_completed",
        detected_language=detection.language,
        detection_confidence=round(detection.confidence, 3),
        sentiment=sentiment.label,
    )

    return {
        "detected_language": detection.language,
        "working_message": working_message,
        "sentiment_label": sentiment.label,
        "sentiment_score": sentiment.compound_score,
    }
