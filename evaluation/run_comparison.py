"""
Comparative evaluation harness (report FR-15, WBS 1.9: "4-variant comparative evaluation").

Two things this script compares, genuinely distinct despite both being called "variants":
  1. Grounding strategy (basic_llm / rag_only / full_system) - all three run against
     whichever LLM_PROVIDER is configured, and differ only in which agents are enabled.
  2. LLM choice (full_system vs finetuned_llama_full) - same grounding (retrieval + action
     both enabled), different model: the configured default provider vs. the actual LoRA
     fine-tuned checkpoint from finetuning/colab_finetune_llama3.ipynb. This is the
     comparison the report's original 4-variant design was actually asking for, and was not
     runnable until a real fine-tuning run existed to compare against (see
     backend/core/llm_provider.py's LlamaProvider).

The finetuned_llama_full variant is skipped, not a hard failure, if no trained adapter is
found locally - this script still runs the first three variants successfully on a machine
that hasn't run fine-tuning, same as before this variant was added.

Variants:
  - basic_llm:           no retrieval, no action agent
  - rag_only:             retrieval enabled, action agent disabled
  - full_system:          retrieval + action both enabled, default LLM_PROVIDER
  - finetuned_llama_full: retrieval + action both enabled, LlamaProvider specifically -
                          skipped automatically if no local adapter exists

Usage:
    venv/bin/python evaluation/run_comparison.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.agents.graph import build_support_graph  # noqa: E402
from backend.core.llm_provider import LlamaProvider, get_llm_provider  # noqa: E402
from backend.core.logging import configure_logging, get_logger  # noqa: E402
from backend.db.models import EvaluationResult, EvaluationRun  # noqa: E402
from backend.db.session import SessionLocal  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from evaluation.metrics import aggregate, score_query  # noqa: E402
from scripts.build_index import load_active_documents  # noqa: E402

logger = get_logger(__name__)

VARIANTS: dict[str, dict[str, bool]] = {
    "basic_llm": {"ablation_disable_retrieval": True, "ablation_disable_action": True},
    "rag_only": {"ablation_disable_retrieval": False, "ablation_disable_action": True},
    "full_system": {"ablation_disable_retrieval": False, "ablation_disable_action": False},
}


def load_eval_queries() -> list[dict]:
    return json.loads((PROJECT_ROOT / "evaluation" / "eval_queries.json").read_text())


def persist_results(variant: str, results: list) -> None:
    db = SessionLocal()
    try:
        run = EvaluationRun(
            run_name=f"comparison_{datetime.now(timezone.utc).isoformat()}", variant=variant
        )
        db.add(run)
        db.flush()
        for r in results:
            db.add(
                EvaluationResult(
                    run_id=run.id,
                    query=r.query,
                    generated_answer=r.response_text,
                    retrieval_relevance_score=(1.0 if r.retrieval_relevant else 0.0)
                    if r.retrieval_relevant is not None
                    else None,
                    response_accuracy_score=r.keyword_coverage,
                    latency_ms=r.latency_ms,
                )
            )
        db.commit()
    finally:
        db.close()


def run_comparison() -> dict[str, dict]:
    queries = load_eval_queries()
    documents = load_active_documents()
    retriever = HybridRetriever()
    retriever.build(documents)
    llm_provider = get_llm_provider()

    logger.info("comparison_started", llm_provider=llm_provider.name, query_count=len(queries))

    all_aggregates = {}
    for variant_name, overrides in VARIANTS.items():
        graph = build_support_graph(retriever, llm_provider)
        query_results = []
        for q in queries:
            start = time.perf_counter()
            result = graph.invoke({"original_message": q["query"], **overrides})
            total_latency_ms = (time.perf_counter() - start) * 1000
            query_results.append(
                score_query(
                    query=q["query"],
                    expected_intent=q["expected_intent"],
                    expected_category=q["expected_category"],
                    expected_keywords=q["expected_keywords"],
                    graph_result=result,
                    total_latency_ms=total_latency_ms,
                )
            )
        agg = aggregate(variant_name, query_results)
        all_aggregates[variant_name] = agg
        persist_results(variant_name, query_results)

        logger.info(
            "variant_completed",
            variant=variant_name,
            intent_accuracy=round(agg.intent_accuracy, 3),
            retrieval_relevance=round(agg.retrieval_relevance, 3) if agg.retrieval_relevance else None,
            keyword_coverage=round(agg.avg_keyword_coverage, 3),
            avg_llm_latency_ms=round(agg.avg_latency_ms, 3),
            avg_total_latency_ms=round(agg.avg_total_latency_ms, 3),
            escalation_rate=round(agg.escalation_rate, 3),
        )

    # Fourth variant: same grounding as full_system, but LlamaProvider specifically rather
    # than whichever provider is globally configured - a genuine LLM-choice comparison, not
    # another grounding-strategy comparison. Constructed directly (not via get_llm_provider,
    # which would silently fall back to mock on failure) so a missing adapter produces a
    # clear skip message here instead of a misleading "comparison" against mock output.
    try:
        finetuned_provider = LlamaProvider()
    except Exception as exc:
        logger.warning("finetuned_llama_variant_skipped", reason=str(exc))
        print(f"\n[skipped] finetuned_llama_full: {exc}\n")
    else:
        variant_name = "finetuned_llama_full"
        full_system_overrides = VARIANTS["full_system"]
        graph = build_support_graph(retriever, finetuned_provider)
        query_results = []
        logger.info(
            "finetuned_llama_variant_started",
            note="CPU inference - this variant is slow, expect several minutes for 20 queries",
        )
        for q in queries:
            start = time.perf_counter()
            result = graph.invoke({"original_message": q["query"], **full_system_overrides})
            total_latency_ms = (time.perf_counter() - start) * 1000
            query_results.append(
                score_query(
                    query=q["query"],
                    expected_intent=q["expected_intent"],
                    expected_category=q["expected_category"],
                    expected_keywords=q["expected_keywords"],
                    graph_result=result,
                    total_latency_ms=total_latency_ms,
                )
            )
        agg = aggregate(variant_name, query_results)
        all_aggregates[variant_name] = agg
        persist_results(variant_name, query_results)
        logger.info(
            "variant_completed",
            variant=variant_name,
            intent_accuracy=round(agg.intent_accuracy, 3),
            retrieval_relevance=round(agg.retrieval_relevance, 3) if agg.retrieval_relevance else None,
            keyword_coverage=round(agg.avg_keyword_coverage, 3),
            avg_llm_latency_ms=round(agg.avg_latency_ms, 3),
            avg_total_latency_ms=round(agg.avg_total_latency_ms, 3),
            escalation_rate=round(agg.escalation_rate, 3),
        )

    return all_aggregates


def print_report(aggregates: dict[str, dict]) -> None:
    print("\n" + "=" * 130)
    print(f"{'Variant':<15}{'Intent Acc':<13}{'Retrieval Rel':<16}{'Keyword Cov':<14}"
          f"{'LLM Latency (ms)':<19}{'Total Latency (ms)':<21}{'PR-1 (<3000ms)':<16}{'Escalation Rate':<17}")
    print("-" * 130)
    for name, agg in aggregates.items():
        rel = f"{agg.retrieval_relevance:.2%}" if agg.retrieval_relevance is not None else "N/A"
        pr1 = "PASS" if agg.avg_total_latency_ms < 3000 else "FAIL"
        print(
            f"{name:<15}{agg.intent_accuracy:<13.2%}{rel:<16}{agg.avg_keyword_coverage:<14.2%}"
            f"{agg.avg_latency_ms:<19.4f}{agg.avg_total_latency_ms:<21.4f}{pr1:<16}{agg.escalation_rate:<17.2%}"
        )
    print("=" * 130)
    print(
        "\nNote: 'LLM Latency' is the LLM provider's generate() call only. 'Total Latency' "
        "wraps the full agent graph (retrieval + action + confidence + guardrails + "
        "translation) and is what PR-1 ('average response time below 3 seconds') actually "
        "measures - see docs/DECISIONS.md for why these were previously conflated."
    )


if __name__ == "__main__":
    configure_logging()
    results = run_comparison()
    print_report(results)

    output_path = PROJECT_ROOT / "evaluation" / "results" / "comparison_latest.json"
    output_path.write_text(
        json.dumps({name: vars(agg) for name, agg in results.items()}, indent=2)
    )
    print(f"\nResults saved to {output_path} and to the evaluation_runs/evaluation_results tables.")
