"""
Trains and evaluates the learned intent classifier (backend/services/intent_model.py).

Data: data/annotated_dataset_v2/{train,validation,test}.jsonl. The classifier is trained on
`working_message` (the English text the orchestrator actually classifies), so Hindi and
Hinglish rows contribute their English normalisation, exactly as in production.

Method, and what keeps the numbers honest:
  1. Hyperparameters (regularisation C, confidence threshold) are chosen on the VALIDATION
     split only.
  2. The reported test numbers come from a model fitted on TRAIN only.
  3. The shipped artifact (data/intent_classifier.joblib) is then refitted on train +
     validation, which is standard, and is therefore slightly stronger than the evaluated
     model; this is stated in the report file.
  4. Three strategies are compared on the same held-out rows: the original keyword rules,
     the learned model alone, and a hybrid (rules first, learned model where the rules say
     "general"). The 20 hand-written evaluation queries are scored separately: the keyword
     rules were written around them, so their 100% there says little.

Caveat to carry into the report: the labels are the generator's intended intents on
LLM-written messages, not human-annotated real customer traffic. A gain here shows the model
generalises across phrasings; it is not a claim about production accuracy.

Usage:
    python scripts/train_intent_classifier.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.intent_classifier import INTENTS, keyword_intent  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "annotated_dataset_v2"
MODEL_PATH = PROJECT_ROOT / "data" / "intent_classifier.joblib"
REPORT_PATH = PROJECT_ROOT / "evaluation" / "results" / "intent_classifier_eval.json"
HAND_WRITTEN = PROJECT_ROOT / "evaluation" / "eval_queries.json"

C_GRID = (1.0, 3.0, 10.0, 30.0, 100.0)
THRESHOLD_GRID = tuple(round(t * 0.05, 2) for t in range(0, 15))   # 0.00 .. 0.70
STRATEGIES = ("keyword", "learned", "hybrid")


def load_split(name: str) -> list[dict]:
    path = DATA_DIR / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_pipeline(C: float):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
        ])),
        ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])


def predict_with_strategy(strategy: str, messages: list[str], model, threshold: float) -> list[str]:
    """Mirrors backend.services.intent_classifier.classify_intent for each strategy."""
    rules = [keyword_intent(m) for m in messages]
    if strategy == "keyword":
        return rules
    probabilities = model.predict_proba(messages)
    learned = [str(model.classes_[row.argmax()]) for row in probabilities]
    confident = [float(row.max()) >= threshold for row in probabilities]
    if strategy == "learned":
        return [l if c else r for l, c, r in zip(learned, confident, rules)]
    return [
        r if r != "general" else (l if c else "general")
        for l, c, r in zip(learned, confident, rules)
    ]


def score(gold: list[str], predicted: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=list(INTENTS), zero_division=0
    )
    return {
        "n": len(gold),
        "accuracy": round(float(accuracy_score(gold, predicted)), 4),
        "macro_f1": round(float(f1_score(gold, predicted, labels=list(INTENTS), average="macro", zero_division=0)), 4),
        "per_intent": {
            intent: {"precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(float(f), 3), "support": int(s)}
            for intent, p, r, f, s in zip(INTENTS, precision, recall, f1, support)
        },
        "confusion_matrix": {
            "labels": list(INTENTS),
            "rows_are_gold_columns_are_predicted": confusion_matrix(gold, predicted, labels=list(INTENTS)).tolist(),
        },
    }


def train_and_evaluate(train: list[dict], validation: list[dict], test: list[dict], hand_written: list[dict]):
    """Returns (model_to_ship, report). Pure function of its inputs, so it is unit-testable."""
    x_train, y_train = [r["working_message"] for r in train], [r["intent"] for r in train]
    x_val, y_val = [r["working_message"] for r in validation], [r["intent"] for r in validation]

    # 1. choose C on validation, learned model alone at threshold 0
    best_c, best_f1 = C_GRID[0], -1.0
    for c in C_GRID:
        model = build_pipeline(c).fit(x_train, y_train)
        f1 = score(y_val, predict_with_strategy("learned", x_val, model, 0.0))["macro_f1"]
        if f1 > best_f1:
            best_c, best_f1 = c, f1
    model = build_pipeline(best_c).fit(x_train, y_train)

    # 2. choose the confidence threshold per strategy on validation
    thresholds = {}
    for strategy in ("learned", "hybrid"):
        scored = [(score(y_val, predict_with_strategy(strategy, x_val, model, t))["macro_f1"], -t) for t in THRESHOLD_GRID]
        thresholds[strategy] = -max(scored)[1]           # ties -> the lower threshold
    thresholds["keyword"] = None

    # 3. evaluate on the held-out test split and the hand-written queries
    x_test, y_test = [r["working_message"] for r in test], [r["intent"] for r in test]
    x_hand, y_hand = [r["query"] for r in hand_written], [r["expected_intent"] for r in hand_written]
    results = {}
    for strategy in STRATEGIES:
        t = thresholds[strategy] or 0.0
        entry = {"test": score(y_test, predict_with_strategy(strategy, x_test, model, t)),
                 "hand_written_20": score(y_hand, predict_with_strategy(strategy, x_hand, model, t))}
        entry["test_by_language_style"] = {
            style: score([y for y, r in zip(y_test, test) if r["language_style"] == style],
                         [p for p, r in zip(predict_with_strategy(strategy, x_test, model, t), test) if r["language_style"] == style])["accuracy"]
            for style in sorted({r["language_style"] for r in test})
        }
        results[strategy] = entry

    # 4. the artifact that ships: same settings, refitted on train + validation
    shipped = build_pipeline(best_c).fit(x_train + x_val, y_train + y_val)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"train": len(train), "validation": len(validation), "test": len(test), "hand_written": len(hand_written)},
        "selected_on_validation": {"C": best_c, "validation_macro_f1_at_selection": best_f1, "confidence_threshold": thresholds},
        "results": results,
        "notes": [
            "Test numbers are from a model fitted on train only; the shipped model is refitted on train+validation.",
            "Labels are the dataset generator's intended intents on LLM-written messages, not human-annotated real traffic.",
            "The keyword rules were written around the 20 hand-written queries, so their score there is not independent evidence.",
        ],
    }
    return shipped, report


def main() -> None:
    import joblib

    train, validation, test = (load_split(n) for n in ("train", "validation", "test"))
    hand = json.loads(HAND_WRITTEN.read_text(encoding="utf-8"))
    shipped, report = train_and_evaluate(train, validation, test, hand)

    joblib.dump(shipped, MODEL_PATH)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"data: {report['data']}")
    print(f"selected on validation: {report['selected_on_validation']}\n")
    print(f"{'strategy':<10}{'test acc':>10}{'test macroF1':>14}{'hand-written 20 acc':>22}")
    for strategy, r in report["results"].items():
        print(f"{strategy:<10}{r['test']['accuracy']:>10.1%}{r['test']['macro_f1']:>14.3f}{r['hand_written_20']['accuracy']:>22.1%}")
    print("\nper-intent test F1:")
    print(f"{'intent':<14}" + "".join(f"{s:>10}" for s in STRATEGIES))
    for intent in INTENTS:
        print(f"{intent:<14}" + "".join(f"{report['results'][s]['test']['per_intent'][intent]['f1']:>10.2f}" for s in STRATEGIES))
    print(f"\nmodel -> {MODEL_PATH}\nreport -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
