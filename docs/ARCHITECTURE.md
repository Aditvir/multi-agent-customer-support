# Architecture

## System overview

```
Customer Query (any language)
        |
        v
  [language_processing]  langdetect -> translate to English -> VADER sentiment
        |
        v
    [orchestrator]  rule-based intent classification, routing decisions
        |
        +----------------+
        |                |
        v                v
 [retrieval_agent]  [action_agent]     <- run in parallel (LangGraph fan-out)
   hybrid search      order/refund
   (BM25 + vector)     lookup (Postgres)
        |                |
        +--------+-------+
                 v
          [response_agent]   <- fan-in: waits for both branches
       context fusion + LLM call
       (sentiment-aware prompt)
                 |
                 v
           [confidence]   weighted retrieval + LLM self-report score
                 |
                 v
           [guardrails]   structural validation, forces escalation on failure
                 |
                 v
     [response_localization]   translate back to customer's language
                 |
                 v
           API response  (+ conversation persisted to Postgres, outside the graph)
```

Every stage above is a real LangGraph node in `backend/agents/graph.py`, and every arrow is
a tested code path (`tests/integration/test_agent_graph.py`), not a diagram of intent.

## Components

### `backend/agents/` - the multi-agent pipeline
- `state.py` - the shared `SupportState` TypedDict every node reads/writes.
- `language_node.py` - detection, translation-to-English, sentiment (in that order:
  translation happens before sentiment because VADER is English-tuned).
- `orchestrator.py` - intent classification, routing flags (`needs_retrieval`,
  `needs_action`), order-ID extraction.
- `retrieval_agent.py` / `action_agent.py` - the two parallel branches.
- `response_agent.py` - builds the grounded prompt, calls the LLM provider.
- `confidence_node.py` - combines retrieval + LLM confidence into a score and escalation
  decision.
- `guardrails_node.py` - validates the response; overrides confidence/escalation on failure.
- `localization_node.py` - translates the response back to the customer's language.
- `graph.py` - wires all of the above into a compiled `StateGraph`.

### `backend/retrieval/` - hybrid search
- `embeddings.py` - locally-fit LSA embedder (see `docs/LIMITATIONS.md` #4 for why not a
  pretrained transformer).
- `bm25_index.py` - lexical search with Porter stemming.
- `vector_store.py` - Qdrant client, in-memory mode.
- `hybrid_retriever.py` - combines both signals with a configurable alpha weight.

### `backend/services/` - stateless business logic, independently testable
`intent_classifier.py`, `confidence.py`, `language.py`, `sentiment.py`, `translation.py`,
`order_lookup.py`, `conversation_store.py`. None of these import from `backend/agents/` -
agents call services, never the reverse, keeping the dependency direction one-way.

### `backend/db/` - persistence
SQLAlchemy models (`models.py`), session management (`session.py`), Alembic migrations
(`migrations/`). Schema covers orders (mock e-commerce data), conversations/messages
(audit trail), knowledge documents (retrieval source-of-truth), escalations, and evaluation
runs/results.

### `backend/core/` - cross-cutting concerns
`config.py` (all settings, one source of truth, no hardcoded values elsewhere), `logging.py`
(structured JSON logging via structlog), `llm_provider.py` (the model abstraction - see
`docs/DECISIONS.md`).

### `backend/api/` + `backend/main.py` - the HTTP surface
Two endpoints (`/api/health`, `/api/chat`), a FastAPI app with lifespan-managed startup
(builds the retriever and compiles the graph once, not per-request), and a global exception
handler for graceful degradation.

### `evaluation/` - the comparative study and ablation harness
Real, runnable scripts producing real numbers (see `docs/DECISIONS.md`'s bug log for what
running them actually caught).

### `finetuning/` - the fine-tuning pipeline
Real dataset generator (runs), real LoRA/training configuration, a syntactically-verified
but never-executed training script (see `docs/LIMITATIONS.md` #1 for why).

## Data flow: where each piece of state comes from

| State field | Set by | Consumed by |
|---|---|---|
| `detected_language`, `working_message` | `language_processing` | orchestrator, all downstream nodes |
| `intent`, `needs_retrieval`, `needs_action` | `orchestrator` | retrieval_agent, action_agent |
| `retrieved_documents`, `retrieval_confidence` | `retrieval_agent` | response_agent, confidence_node |
| `action_result`, `action_error` | `action_agent` | response_agent |
| `response_text`, `llm_confidence_hint` | `response_agent` | confidence_node, guardrails_node |
| `confidence_score`, `escalated` | `confidence_node`, can be overridden by `guardrails_node` | API response, persistence |
| `response_localized` | `response_localization` | API response |

## Why a graph instead of a linear pipeline

Retrieval and action lookups are independent of each other - neither needs the other's
output - so they run as parallel branches rather than sequential steps. This isn't just
faster; it makes the ablation harness's component-disabling flags (`evaluation/ablation.py`)
a clean state-flag mechanism rather than requiring separate pipeline variants to maintain.

## Where a real deployment would differ from this prototype

See `docs/LIMITATIONS.md` for the full, itemized list. In short: swap `MockProvider` for a
real fine-tuned model behind `LlamaProvider`, point `VectorStore` at a real Qdrant server
instead of in-memory mode, wire `GoogleTranslateProvider` up to a real MT API, and replace
the manual `build_index.py` trigger with the Redis Streams consumer WBS 1.3.6/1.3.7
describes. None of these require changing the agents, the API, or the database schema.
