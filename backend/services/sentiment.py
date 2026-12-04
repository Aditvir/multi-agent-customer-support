"""
Sentiment analysis (report FR-5) using VADER.

VADER is English-tuned, which is exactly why the pipeline order matters (see
backend/agents/language_node.py): translate to English first, then run sentiment on the
English working text - never on the original non-English message.
"""
from __future__ import annotations

from dataclasses import dataclass

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

# VADER's negation handling has a narrow window: "I am not satisfied with customer
# support" scores +0.09 (positive) because "support" alone is a strongly positive lexicon
# word (+0.40) sitting too far from "not" for VADER's negation dampening to reach it -
# confirmed empirically, not hypothesised: swapping "support" for a neutral noun like
# "product" in the same sentence correctly scores -0.33 (negative). Since this is a
# customer support system, "support" and "service" are exactly the nouns a genuine
# complaint is likely to use, making this a real, demonstrated failure mode rather than an
# obscure edge case. A scope-informed override for a concrete phrase, the same pattern
# backend/services/language.py already uses for its own detection correction.
_NEGATIVE_OVERRIDE_PHRASES = (
    "not satisfied", "unsatisfied", "dissatisfied", "not happy", "not pleased",
    "not impressed",
)


@dataclass
class SentimentResult:
    label: str  # "positive" | "neutral" | "negative"
    compound_score: float


def analyze_sentiment(text: str) -> SentimentResult:
    scores = _analyzer.polarity_scores(text)
    compound = scores["compound"]
    lowered = text.lower()

    if compound >= 0.05:
        label = "positive"
        if any(phrase in lowered for phrase in _NEGATIVE_OVERRIDE_PHRASES):
            label = "negative"
            compound = min(compound, -0.05)
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    return SentimentResult(label=label, compound_score=compound)
