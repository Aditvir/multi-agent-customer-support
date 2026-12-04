"""
Retrieval and confidence experiments (offline: no LLM, no API quota).

Question 1 - which retrieval method should the Retrieval Agent use?
  BM25 only, dense only (pretrained bge-small, and the offline LSA baseline), and the hybrid at every
  alpha. Metrics: Hit@1, Hit@3 (the response agent puts the top 3 documents in the prompt) and MRR@5,
  with bootstrap 95% confidence intervals. alpha is chosen on a development half and reported on the
  other half, so the reported figure is not tuned on the data it is measured on.

Question 2 - does the confidence score actually separate good retrievals from bad ones?
  The production score is 0.6 * retrieval + 0.4 * LLM hint, and escalation fires below 0.55. Retrieval
  scores are min-max normalised per query, which makes them relative. This measures what that does, and
  compares it with absolute signals (raw cosine, raw BM25, margin, and a small calibrated model).

Queries: the dataset v2 messages (English form), each labelled through the situation it was written from
(evaluation/retrieval_labels.json), plus the 20 hand-written evaluation queries, plus off-topic queries.

Usage:
    python evaluation/retrieval_eval.py            # writes evaluation/results/retrieval_eval.json
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import settings  # noqa: E402
from backend.retrieval import embeddings as embedding_module  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever, _normalize  # noqa: E402
from backend.services.intent_classifier import keyword_intent  # noqa: E402

KB_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "kb_documents.json"
LABELS_PATH = PROJECT_ROOT / "evaluation" / "retrieval_labels.json"
RAW_QUERIES = PROJECT_ROOT / "data" / "annotated_dataset_v2" / "work" / "raw_queries.jsonl"
OUT_PATH = PROJECT_ROOT / "evaluation" / "results" / "retrieval_eval.json"

POOL = 20                       # candidate pool per signal, as HybridRetriever uses for top_k=5
ALPHAS = [round(i / 10, 1) for i in range(11)]
LIVE_LLM_HINT = 0.75            # what the Groq/Claude providers report (backend/core/llm_provider.py)
RETRIEVAL_WEIGHT, LLM_WEIGHT = 0.6, 0.4
THRESHOLD = 0.55                # settings.escalation_confidence_threshold default
METRICS = ("hit1", "hit3", "mrr5")


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested)
# --------------------------------------------------------------------------------------
def rank(bm25: dict[int, float], vector: dict[int, float], alpha: float) -> list[tuple[int, float]]:
    """The exact score combination HybridRetriever.search performs, on precomputed signal scores."""
    bm25_norm, vector_norm = _normalize(bm25), _normalize(vector)
    scored = [
        (doc_id, alpha * vector_norm.get(doc_id, 0.0) + (1 - alpha) * bm25_norm.get(doc_id, 0.0))
        for doc_id in set(bm25) | set(vector)
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def query_metrics(ranked_ids: list[int], relevant: set[int]) -> dict[str, float]:
    reciprocal = 0.0
    for position, doc_id in enumerate(ranked_ids[:5], start=1):
        if doc_id in relevant:
            reciprocal = 1.0 / position
            break
    return {
        "hit1": float(bool(ranked_ids[:1]) and ranked_ids[0] in relevant),
        "hit3": float(any(d in relevant for d in ranked_ids[:3])),
        "mrr5": reciprocal,
    }


def bootstrap(values: list[float], resamples: int = 2000, seed: int = 13) -> dict[str, float]:
    """Mean with a percentile 95% confidence interval."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return {
        "mean": round(sum(values) / n, 4),
        "lo": round(means[int(0.025 * resamples)], 4),
        "hi": round(means[int(0.975 * resamples) - 1], 4),
    }


def split_half(items: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Dev/test halves, stratified by group so every situation appears in both."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        groups[item["group"]].append(item)
    dev, test = [], []
    for key in sorted(groups):
        members = groups[key][:]
        rng.shuffle(members)
        cut = len(members) // 2
        dev.extend(members[:cut])
        test.extend(members[cut:])
    return dev, test


def production_confidence(top_combined: float, llm_hint: float = LIVE_LLM_HINT) -> float:
    return RETRIEVAL_WEIGHT * top_combined + LLM_WEIGHT * llm_hint


def threshold_curve(scores: list[float], correct: list[int], points: int = 41) -> list[dict]:
    """For thresholds across the score range: the share of queries escalated (score below the
    threshold) and the accuracy of the ones answered."""
    ordered = sorted(scores)
    thresholds = sorted({ordered[min(len(ordered) - 1, int(i / (points - 1) * len(ordered)))] for i in range(points)})
    curve = []
    for t in thresholds:
        answered = [c for s, c in zip(scores, correct) if s >= t]
        if answered:
            curve.append({
                "threshold": round(float(t), 4),
                "escalation_rate": round(1 - len(answered) / len(scores), 4),
                "answered_accuracy": round(sum(answered) / len(answered), 4),
            })
    return curve


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_documents() -> list[dict]:
    return [{"id": i, **doc} for i, doc in enumerate(json.loads(KB_PATH.read_text(encoding="utf-8")), start=1)]


def load_queries(documents: list[dict]) -> tuple[list[dict], list[str]]:
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    title_to_id = {d["title"]: d["id"] for d in documents}

    def ids(titles: list[str]) -> set[int]:
        return {title_to_id[t] for t in titles}          # KeyError on a mistyped title, on purpose

    queries = []
    unknown = set()
    for line in RAW_QUERIES.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("empty") or row["intent"] in ("general", "order_status"):
            continue                                     # no policy document answers these
        if row["situation"] not in labels["situations"]:
            unknown.add(row["situation"])
            continue
        relevant = ids(labels["situations"][row["situation"]])
        if relevant:
            queries.append({"text": row["english"], "relevant": relevant, "group": row["situation"],
                            "source": "dataset_v2", "language_style": row["language_style"]})
    if unknown:
        raise SystemExit(f"Situations without a label: {sorted(unknown)}")
    for text, titles in labels["hand_written"].items():
        queries.append({"text": text, "relevant": ids(titles), "group": "hand_written",
                        "source": "hand_written", "language_style": "en"})
    return queries, labels["out_of_scope"]


def build_retriever(provider: str, documents: list[dict]) -> HybridRetriever:
    settings.embedding_provider = provider
    embedding_module._provider = None                     # the factory caches one per process
    retriever = HybridRetriever()
    retriever.build(documents)
    actual = embedding_module.get_embedding_provider().name
    if actual != provider:
        raise SystemExit(f"Asked for '{provider}' embeddings but got '{actual}' (model download failed?)")
    return retriever


def retrieve_signals(retriever: HybridRetriever, text: str) -> tuple[dict, dict]:
    return retriever._bm25.search(text, top_k=POOL), retriever._vector_store.search(text, top_k=POOL)


# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------
def evaluate(signals: list[tuple], queries: list[dict], alpha: float) -> list[dict]:
    return [query_metrics([d for d, _ in rank(bm, vec, alpha)], q["relevant"]) for (bm, vec), q in zip(signals, queries)]


def summarise(per_query: list[dict]) -> dict:
    return {m: bootstrap([row[m] for row in per_query]) for m in METRICS}


def retrieval_experiment(documents: list[dict], dev: list[dict], test: list[dict]) -> tuple[dict, dict]:
    results: dict = {}
    cache: dict = {}
    for provider in ("fastembed", "lsa"):
        retriever = build_retriever(provider, documents)
        cache[provider] = {
            "retriever": retriever,
            "dev": [retrieve_signals(retriever, q["text"]) for q in dev],
            "test": [retrieve_signals(retriever, q["text"]) for q in test],
        }

    sweep = {}
    for alpha in ALPHAS:
        sweep[str(alpha)] = {
            split: {m: round(sum(r[m] for r in rows) / len(rows), 4) for m in METRICS}
            for split, rows in (("dev", evaluate(cache["fastembed"]["dev"], dev, alpha)),
                                ("test", evaluate(cache["fastembed"]["test"], test, alpha)))
        }
    # best alpha on DEV only; ties -> closest to the current default 0.5
    best_alpha = max(ALPHAS, key=lambda a: (sweep[str(a)]["dev"]["mrr5"], -abs(a - 0.5)))

    methods = {
        "BM25 only": ("fastembed", 0.0),
        "Dense only (LSA)": ("lsa", 1.0),
        "Dense only (bge-small)": ("fastembed", 1.0),
        "Hybrid (BM25 + LSA), alpha 0.5": ("lsa", 0.5),
        "Hybrid (BM25 + bge-small), alpha 0.5": ("fastembed", 0.5),
        f"Hybrid (BM25 + bge-small), alpha {best_alpha} (tuned on dev)": ("fastembed", best_alpha),
    }
    per_query = {}
    for name, (provider, alpha) in methods.items():
        per_query[name] = evaluate(cache[provider]["test"], test, alpha)
        by_style = defaultdict(list)
        for row, q in zip(per_query[name], test):
            by_style[q["language_style"]].append(row["mrr5"])
        results[name] = {**summarise(per_query[name]),
                         "mrr5_by_language_style": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_style.items())}}

    hybrid_name = "Hybrid (BM25 + bge-small), alpha 0.5"
    tuned_name = f"Hybrid (BM25 + bge-small), alpha {best_alpha} (tuned on dev)"
    paired = {}
    for first, other in ((hybrid_name, "BM25 only"), (hybrid_name, "Dense only (bge-small)"),
                         (tuned_name, "Dense only (bge-small)"), (tuned_name, hybrid_name)):
        paired[f"{first} minus {other}"] = {
            m: bootstrap([a[m] - b[m] for a, b in zip(per_query[first], per_query[other])]) for m in METRICS
        }
    return {"methods": results, "alpha_sweep": sweep, "best_alpha_on_dev": best_alpha, "paired_differences": paired}, cache


def confidence_features(signals: tuple) -> dict:
    bm25, vector = signals
    cosines = sorted(vector.values(), reverse=True)
    ranked = rank(bm25, vector, settings.hybrid_alpha)
    return {
        "top_combined": ranked[0][1] if ranked else 0.0,
        "top1_id": ranked[0][0] if ranked else None,
        "cosine_top": cosines[0] if cosines else 0.0,
        "cosine_margin": (cosines[0] - cosines[1]) if len(cosines) > 1 else 0.0,
        "bm25_top": max(bm25.values()) if bm25 else 0.0,
    }


def confidence_experiment(cache: dict, dev: list[dict], test: list[dict], out_of_scope: list[str]) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    retriever = cache["fastembed"]["retriever"] = build_retriever("fastembed", load_documents())
    settings.hybrid_alpha = 0.7  # the adopted setting
    rng = random.Random(7)
    off = out_of_scope[:]
    rng.shuffle(off)
    off_dev, off_test = off[: len(off) // 2], off[len(off) // 2 :]

    def rows(queries: list[dict], off_topic: list[str]) -> list[dict]:
        out = []
        for q in queries:
            f = confidence_features(retrieve_signals(retriever, q["text"]))
            out.append({**f, "in_scope": 1, "correct": int(f["top1_id"] in q["relevant"]), "text": q["text"]})
        for text in off_topic:
            f = confidence_features(retrieve_signals(retriever, text))
            out.append({**f, "in_scope": 0, "correct": 0, "text": text})
        return out

    dev_rows, test_rows = rows(dev, off_dev), rows(test, off_test)

    def matrix(data):
        return [[r["cosine_top"], math.log1p(r["bm25_top"]), r["cosine_margin"]] for r in data]

    model = LogisticRegression(max_iter=1000).fit(matrix(dev_rows), [r["correct"] for r in dev_rows])
    for data in (dev_rows, test_rows):
        for r, p in zip(data, model.predict_proba(matrix(data))[:, 1]):
            r["calibrated"] = float(p)
            r["production"] = production_confidence(r["top_combined"])

    signals = {
        "Production score (relative)": "production",
        "BM25 top score": "bm25_top",
        "Cosine margin (1st - 2nd)": "cosine_margin",
        "Cosine similarity of top doc": "cosine_top",
        "Calibrated model (cosine, BM25, margin)": "calibrated",
    }
    correct = [r["correct"] for r in test_rows]
    scope = [r["in_scope"] for r in test_rows]
    auc = {
        name: {"retrieved_right_document": round(float(roc_auc_score(correct, [r[key] for r in test_rows])), 4),
               "in_scope_vs_off_topic": round(float(roc_auc_score(scope, [r[key] for r in test_rows])), 4)}
        for name, key in signals.items()
    }
    curves = {name: threshold_curve([r[key] for r in test_rows], correct) for name, key in signals.items()}

    # A candidate fix, evaluated honestly: also escalate when even the best document is not similar
    # enough in ABSOLUTE terms. The cut-off is chosen on dev (to wrongly escalate at most a given share
    # of in-scope queries) and measured on test.
    similarity_rule = []
    dev_in_scope = sorted(r["cosine_top"] for r in dev_rows if r["in_scope"])
    for budget in (0.01, 0.02, 0.05):
        cut = dev_in_scope[int(budget * len(dev_in_scope))]
        in_scope = [r for r in test_rows if r["in_scope"]]
        off_topic = [r for r in test_rows if not r["in_scope"]]
        similarity_rule.append({
            "dev_budget_for_wrongly_escalated_in_scope": budget,
            "min_cosine": round(float(cut), 4),
            "test_in_scope_escalated": round(sum(r["cosine_top"] < cut for r in in_scope) / len(in_scope), 4),
            "test_off_topic_caught": round(sum(r["cosine_top"] < cut for r in off_topic) / len(off_topic), 4),
            "test_accuracy_of_answered_in_scope": round(
                sum(r["correct"] for r in in_scope if r["cosine_top"] >= cut)
                / max(1, sum(r["cosine_top"] >= cut for r in in_scope)), 4),
        })

    everything = dev_rows + test_rows
    off_rows = [r for r in everything if not r["in_scope"]]
    production = [r["production"] for r in everything]
    routed_general = sum(keyword_intent(r["text"]) == "general" for r in off_rows)
    return {
        "production_escalation_with_a_live_llm": {
            "formula": f"{RETRIEVAL_WEIGHT} * top_combined + {LLM_WEIGHT} * {LIVE_LLM_HINT}; escalate if < {THRESHOLD}",
            "queries": len(everything),
            "minimum_confidence_observed": round(min(production), 4),
            "theoretical_minimum_when_retrieval_runs": round(production_confidence(settings.hybrid_alpha), 4),
            "escalated": sum(p < THRESHOLD for p in production),
            "off_topic_queries": len(off_rows),
            "off_topic_escalated_by_confidence": sum(r["production"] < THRESHOLD for r in off_rows),
            "off_topic_median_top_combined": round(sorted(r["top_combined"] for r in off_rows)[len(off_rows) // 2], 4),
            "off_topic_routed_to_general_so_retrieval_is_skipped": routed_general,
        },
        "min_similarity_rule": similarity_rule,
        "signal_auc_on_test": auc,
        "threshold_curves_on_test": curves,
        "test_distributions": [
            {k: round(r[k], 4) for k in ("production", "cosine_top", "calibrated")} | {"correct": r["correct"], "in_scope": r["in_scope"]}
            for r in test_rows
        ],
        "calibrated_model": {"features": ["cosine_top", "log1p(bm25_top)", "cosine_margin"],
                             "coefficients": [round(float(c), 4) for c in model.coef_[0]],
                             "intercept": round(float(model.intercept_[0]), 4)},
        "base_rate_correct_on_test": round(sum(correct) / len(correct), 4),
    }


def main() -> None:
    documents = load_documents()
    queries, out_of_scope = load_queries(documents)
    dev, test = split_half(queries)
    print(f"documents={len(documents)} labelled queries={len(queries)} (dev {len(dev)} / test {len(test)}) off-topic={len(out_of_scope)}")

    retrieval, cache = retrieval_experiment(documents, dev, test)
    confidence = confidence_experiment(cache, dev, test, out_of_scope)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"documents": len(documents), "labelled_queries": len(queries), "dev": len(dev), "test": len(test),
                 "dataset_v2_queries": sum(q["source"] == "dataset_v2" for q in queries),
                 "hand_written_queries": sum(q["source"] == "hand_written" for q in queries),
                 "off_topic": len(out_of_scope), "situations": len({q["group"] for q in queries}) - 1},
        "retrieval": retrieval,
        "confidence": confidence,
        "caveats": [
            "Queries are LLM-written (dataset v2) plus 18 hand-written; not real customer traffic.",
            "Relevance labels are assigned per situation by the AI assistant that built the harness; spot-check before quoting.",
            "Queries sharing a situation are related, so the bootstrap intervals are somewhat optimistic.",
            "38 documents is a small corpus; absolute figures will not transfer to a large knowledge base.",
        ],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{'method (test split)':<58}{'Hit@1':>16}{'Hit@3':>16}{'MRR@5':>16}")
    for name, r in retrieval["methods"].items():
        print(f"{name:<58}" + "".join(f"{r[m]['mean']:>8.3f} [{r[m]['lo']:.2f}-{r[m]['hi']:.2f}]"[-16:].rjust(16) for m in METRICS))
    print("\npaired differences (mean [95% CI]):")
    for name, r in retrieval["paired_differences"].items():
        print(f"  {name}: " + "  ".join(f"{m} {r[m]['mean']:+.3f} [{r[m]['lo']:+.3f},{r[m]['hi']:+.3f}]" for m in METRICS))
    print(f"\nbest alpha on dev: {retrieval['best_alpha_on_dev']}")
    print("\nconfidence with a live LLM:", json.dumps(confidence["production_escalation_with_a_live_llm"], indent=1))
    print(f"\n{'signal (test)':<44}{'AUC: right doc':>16}{'AUC: in scope':>16}")
    for name, a in confidence["signal_auc_on_test"].items():
        print(f"{name:<44}{a['retrieved_right_document']:>16.3f}{a['in_scope_vs_off_topic']:>16.3f}")
    print("\nescalate-if-best-cosine-below rule (cut chosen on dev, measured on test):")
    for r in confidence["min_similarity_rule"]:
        print(f"  cut={r['min_cosine']:.3f}  in-scope wrongly escalated={r['test_in_scope_escalated']:.1%}  "
              f"off-topic caught={r['test_off_topic_caught']:.0%}  accuracy of answered={r['test_accuracy_of_answered_in_scope']:.1%}")
    print(f"base rate (top-1 correct) on test: {confidence['base_rate_correct_on_test']:.1%}")
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
