"""
Builds the multi-agent LangGraph (report FR-7, WBS 1.5.5 "LangGraph State Management Setup").

Topology:
    START -> input_guardrails --(blocked)--> blocked_response -> END
                  |
                (ok)
                  v
             language_processing -> orchestrator -> retrieval_agent -+
                                                 -> action_agent  -+-> response_agent
                                                                       -> confidence
                                                                       -> guardrails
                                                                       -> response_localization
                                                                       -> END

input_guardrails screens the raw customer message for prompt-injection attempts; a blocked
message never reaches language detection, retrieval or the LLM (backend/agents/
input_guardrails_node.py).

retrieval_agent and action_agent run as parallel branches from orchestrator; response_agent
is a genuine fan-in node that LangGraph runs only once both branches have completed in the
same superstep, which is exercised explicitly in tests/integration/test_agent_graph.py.

guardrails runs after confidence (not before) so that a validation failure's forced
escalation is the final word on confidence_score/escalated - if it ran first, confidence_node
would simply overwrite its decision with its own computation.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.agents.action_agent import action_node
from backend.agents.confidence_node import confidence_node
from backend.agents.guardrails_node import guardrails_node
from backend.agents.input_guardrails_node import (
    blocked_response_node,
    input_guardrails_node,
    route_after_input_guardrails,
)
from backend.agents.language_node import language_processing_node
from backend.agents.localization_node import response_localization_node
from backend.agents.orchestrator import orchestrator_node
from backend.agents.response_agent import make_response_node
from backend.agents.retrieval_agent import make_retrieval_node
from backend.agents.state import SupportState
from backend.core.llm_provider import LLMProvider
from backend.retrieval.hybrid_retriever import HybridRetriever


def build_support_graph(
    retriever: HybridRetriever, llm_provider: LLMProvider
) -> CompiledStateGraph:
    graph = StateGraph(SupportState)

    graph.add_node("input_guardrails", input_guardrails_node)
    graph.add_node("blocked_response", blocked_response_node)
    graph.add_node("language_processing", language_processing_node)
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("retrieval_agent", make_retrieval_node(retriever))
    graph.add_node("action_agent", action_node)
    graph.add_node("response_agent", make_response_node(llm_provider))
    graph.add_node("confidence", confidence_node)
    graph.add_node("guardrails", guardrails_node)
    graph.add_node("response_localization", response_localization_node)

    graph.add_edge(START, "input_guardrails")
    graph.add_conditional_edges(
        "input_guardrails",
        route_after_input_guardrails,
        {"ok": "language_processing", "blocked": "blocked_response"},
    )
    graph.add_edge("blocked_response", END)
    graph.add_edge("language_processing", "orchestrator")
    graph.add_edge("orchestrator", "retrieval_agent")
    graph.add_edge("orchestrator", "action_agent")
    graph.add_edge("retrieval_agent", "response_agent")
    graph.add_edge("action_agent", "response_agent")
    graph.add_edge("response_agent", "confidence")
    graph.add_edge("confidence", "guardrails")
    graph.add_edge("guardrails", "response_localization")
    graph.add_edge("response_localization", END)

    return graph.compile()
