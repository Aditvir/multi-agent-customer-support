"""
Ablation study (report WBS 1.9.3, PPT: "5 ablation experiments removing one component at a
time... each producing a measurable performance drop").

Honest scope note: the report's ablation table has 5 rows. We implement 3 for real - the
ones this prototype actually has a component to remove:

  - without_sentiment:  disables the sentiment-aware prompt instruction (backend/agents/
                        response_agent.py)
  - without_rag:        disables the Retrieval Agent (action agent stays on)
  - without_multiagent: disables both Retrieval and Action agents - the orchestrator still
                        runs but contributes nothing, approximating "no multi-agent value"

The other two rows in the report's table - "without fine-tuning" and "without feedback
loop" - aren't implementable here because those components themselves were never built to
prototype scale (see docs/LIMITATIONS.md: no GPU for a real fine-tuning run, no Redis
Streams auto-reindexing pipeline). We report them as not_applicable rather than fabricate a
number, which is worse than an honest gap.

Usage:
    venv/bin/python evaluation/ablation.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.agents.graph import build_support_graph  # noqa: E402
from backend.core.llm_provider import get_llm_provider  # noqa: E402
from backend.core.logging import configure_logging, get_logger  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from evaluation.metrics import aggregate, score_query  # noqa: E402
from evaluation.run_comparison import load_eval_queries  # noqa: E402
from scripts.build_index import load_active_documents  # noqa: E402

logger = get_logger(__name__)

ABLATIONS: dict[str, dict[str, bool]] = {
    "full_system_baseline": {},
    "without_sentiment": {"ablation_disable_sentiment_prompt": True},
    "without_rag": {"ablation_disable_retrieval": True},
    "without_multiagent": {"ablation_disable_retrieval": True, "ablation_disable_action": True},
}

NOT_APPLICABLE = {
    "without_fine_tuning": (
        "No fine-tuned model exists in this prototype - real LoRA fine-tuning requires GPU "
        "hours not available in this environment (see docs/LIMITATIONS.md and finetuning/). "
        "The pipeline that WOULD produce a fine-tuned model to ablate is scaffolded but not "
        "executed."
    ),
    "without_feedback_loop": (
        "The event-driven Redis Streams re-indexing pipeline (WBS 1.3.6/1.3.7) is now "
        "implemented (backend/services/kb_reindex_consumer.py) - but it isn't something this "
        "per-query comparison methodology can ablate: it acts on the knowledge-base corpus "
        "asynchronously, between requests, not inside a single query's response generation, "
        "so there's no per-query 'with/without' toggle to flip the way there is for "
        "sentiment-aware prompting or retrieval. Its effect is better demonstrated directly "
        "(see tests/api/test_admin_api.py::test_reindex_consumer_picks_up_a_new_document) "
        "than approximated as a coverage-drop percentage here."
    ),
}


def run_ablation_study() -> dict:
    queries = load_eval_queries()
    documents = load_active_documents()
    retriever = HybridRetriever()
    retriever.build(documents)
    llm_provider = get_llm_provider()

    aggregates = {}
    for name, overrides in ABLATIONS.items():
        graph = build_support_graph(retriever, llm_provider)
        results = []
        for q in queries:
            start = time.perf_counter()
            graph_result = graph.invoke({"original_message": q["query"], **overrides})
            total_latency_ms = (time.perf_counter() - start) * 1000
            results.append(
                score_query(
                    query=q["query"],
                    expected_intent=q["expected_intent"],
                    expected_category=q["expected_category"],
                    expected_keywords=q["expected_keywords"],
                    graph_result=graph_result,
                    total_latency_ms=total_latency_ms,
                )
            )
        aggregates[name] = aggregate(name, results)
        logger.info("ablation_variant_completed", variant=name, keyword_coverage=round(
            aggregates[name].avg_keyword_coverage, 3
        ))

    baseline = aggregates["full_system_baseline"].avg_keyword_coverage
    drops = {}
    for name, agg in aggregates.items():
        if name == "full_system_baseline":
            continue
        drop_pct = ((baseline - agg.avg_keyword_coverage) / baseline * 100) if baseline > 0 else 0.0
        drops[name] = drop_pct

    return {"aggregates": aggregates, "drops": drops, "baseline_keyword_coverage": baseline}


def print_report(study: dict) -> None:
    print("\n" + "=" * 100)
    print(f"Baseline (full system) keyword coverage: {study['baseline_keyword_coverage']:.2%}\n")
    print(
        f"{'Component Removed':<22}{'Keyword Coverage':<19}{'Retrieval Relevance':<21}"
        f"{'Kw. Coverage Drop':<19}{'Impact'}"
    )
    print("-" * 100)
    for name, drop_pct in study["drops"].items():
        agg = study["aggregates"][name]
        rel = f"{agg.retrieval_relevance:.2%}" if agg.retrieval_relevance is not None else "N/A"
        impact = "Critical" if drop_pct > 20 else "High" if drop_pct > 10 else "Moderate" if drop_pct > 0 else "None measured"
        print(f"{name:<22}{agg.avg_keyword_coverage:<19.2%}{rel:<21}{drop_pct:<19.1f}{impact}")
    print("-" * 100)
    for name, reason in NOT_APPLICABLE.items():
        print(f"{name:<22}{'N/A':<19}{'N/A':<21}{'N/A':<19}Not implemented in 6-day scope")
    print("=" * 100)
    print(
        "\nNote on without_rag / without_multiagent showing ~0% keyword-coverage drop: this "
        "is a real, verified property of evaluating with MockProvider, not a bug in the "
        "ablation. MockProvider incorporates retrieved ORDER context into its response (see "
        "backend/core/llm_provider.py) but does not weave retrieved DOCUMENT content into "
        "its templated text - so removing retrieval correctly zeroes out Retrieval Relevance "
        "above without changing the mock's canned response wording. A real LLM (LLM_PROVIDER="
        "claude with a live key) would show a keyword-coverage drop here too, since it "
        "actually reads retrieved document content when composing its answer."
    )


if __name__ == "__main__":
    configure_logging()
    study = run_ablation_study()
    print_report(study)

    output_path = PROJECT_ROOT / "evaluation" / "results" / "ablation_latest.json"
    output_path.write_text(
        json.dumps(
            {
                "baseline_keyword_coverage": study["baseline_keyword_coverage"],
                "drops_pct": study["drops"],
                "not_applicable": NOT_APPLICABLE,
            },
            indent=2,
        )
    )
    print(f"\nResults saved to {output_path}")
