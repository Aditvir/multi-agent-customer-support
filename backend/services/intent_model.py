"""
Learned intent classifier (TF-IDF + logistic regression), trained by
scripts/train_intent_classifier.py on dataset v2 and loaded here at runtime.

Why it exists: the keyword rules in intent_classifier.py were written around the 20 evaluation
queries and score 100% on them, but on an independent set of LLM-written customer messages they
agree with the intended intent only ~47% of the time, and most misses fall to "general", which
skips retrieval and the order lookup entirely (docs/DECISIONS.md, "Learned intent classifier").
A small statistical model generalises to phrasings the rules never listed.

Deliberately light: scikit-learn only (already a dependency), no network, no GPU, so it works
in CI and in every deployment environment the rest of the system supports. If the model file is
missing or unreadable, `predict` returns None and the caller falls back to the keyword rules,
so a deployment without the artifact degrades instead of failing.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from backend.core.logging import get_logger

logger = get_logger(__name__)

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "intent_classifier.joblib"


@lru_cache(maxsize=4)
def load_model(path: str = str(MODEL_PATH)):
    """The fitted sklearn Pipeline, or None if it is absent or cannot be loaded. Cached, so
    the file is read once per process."""
    model_path = Path(path)
    if not model_path.exists():
        logger.warning("intent_model_missing_using_keyword_rules", path=str(model_path))
        return None
    try:
        import joblib

        return joblib.load(model_path)
    except Exception:  # noqa: BLE001 - a corrupt/incompatible artifact must not take the API down
        logger.error("intent_model_load_failed_using_keyword_rules", path=str(model_path), exc_info=True)
        return None


def predict(message: str, model=None) -> tuple[str, float] | None:
    """(intent, probability of that intent), or None when no model is available."""
    model = model if model is not None else load_model()
    if model is None:
        return None
    probabilities = model.predict_proba([message])[0]
    best = int(probabilities.argmax())
    return str(model.classes_[best]), float(probabilities[best])
