# Test Plan

Agentic Customer Support System, Capstone CPG 2026-289. Companion to `docs/TEST_REPORT.md`, which is
generated from a real run of this plan (`python scripts/generate_test_report.py`) and holds the
test cases, results, coverage and the requirement-traceability matrix.

## 1. Purpose and scope

**Purpose:** show, repeatably, that the system does what the approved SRS (report Section 2.2) asks,
and say plainly where the evidence is weaker or missing.

**In scope:** the FastAPI backend, the LangGraph agent pipeline (input guardrails, language
processing, orchestrator, retrieval, action, response, confidence, output guardrails, localisation),
hybrid retrieval, the persistence layer, the admin/knowledge-base and escalation APIs, security
controls, monitoring metrics, the evaluation harness, and the dataset and fine-tuning pipeline code.

**Out of scope of automated testing (covered by other means, see Section 7):** response *quality* of
a live LLM, GPU training and generation, browser UI behaviour, and sustained multi-host load.

## 2. Test levels and approach

| Level | What it checks | Tooling | Dependencies |
|---|---|---|---|
| **Unit** | One function or service in isolation: language detection, translation, sentiment, intent classification, retrieval, guardrails, rate limiting, confidence, metrics, dataset validation | pytest | none (mock provider, offline embeddings/translation) |
| **Integration** | The whole LangGraph pipeline end to end, including parallel fan-out/fan-in of the retrieval and action agents | pytest | real PostgreSQL with seeded orders and knowledge base |
| **API / system** | The running FastAPI app through its lifespan: chat, health, admin, request-ID middleware | pytest + FastAPI `TestClient` | real PostgreSQL and Redis |
| **Load** | Concurrency and rate limiting under burst traffic (PR-5, PR-7) | `scripts/load_test.py` | running app, PostgreSQL, Redis |
| **Experimental / evaluation** | Quality and performance of the pipeline versus alternatives: comparative study, ablation, intent-classifier comparison, dataset v2 model comparison | `evaluation/`, `scripts/train_intent_classifier.py`, Colab notebook | see Section 6 |
| **Smoke / demonstration** | The deployed stack end to end: demo scenarios, access control, metrics, Prometheus, every Grafana panel | `scripts/smoke_test.py`, `docs/DEMO.md` | full Docker stack |

**Why a deterministic mock LLM in the automated suite:** a live model is non-deterministic, costs
quota, and needs a network. The mock provider parses the same prompt the real pipeline builds and
weaves order data into its reply, so it still exercises retrieval, routing, grounding, confidence and
escalation. It is a test double, and the report must never present its output as model quality.

## 3. Method: verification first

Every subsystem was built, executed against real input, and inspected before the next was layered on.
The method is judged by what it finds. Defects it surfaced, each now with a regression test:

- *Original build (8):* a response generator that ignored its context; template selection scanning the
  wrong scope; a storage-lock conflict seen only when components ran together; substring "late" matching
  inside "escalate"; Python's `isalpha()` misclassifying Devanagari; `langdetect` confidently
  mislabelling short English; a database outage that crashed requests; a headline metric that looked flat.
- *Mid-semester evaluation (2):* a race on the shared embedding provider; `/api/health` reporting "ok"
  with Postgres or Redis down. *Demo rehearsal (1):* "I am not satisfied with customer support" scored
  positive.
- *This round:* the output guardrail's system-prompt-leak check never ran in production (it was passed an
  empty prompt); a Hindi prompt-injection pattern that could never match because `\w` skips Devanagari
  vowel signs; the admin tests leaving a growing pile of inactive rows in the real database;
  dataset-pipeline defects found by piloting on real teacher output (a message naming a different order
  than planned, order status contradicting the intent, non-breaking hyphens, failed items never retried).

## 4. Test environment and data

- **Automated suite** runs as CI does: `LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=lsa`,
  `TRANSLATION_PROVIDER=dictionary`, PostgreSQL 16 and Redis 7 via `docker compose`.
- **Data:** 30 deterministic seeded orders (`scripts/seed_db.py`, `ORD10007` seeded delayed for the demo),
  a 38-document policy knowledge base, 20 hand-written evaluation queries
  (`evaluation/eval_queries.json`), and dataset v2 (`data/annotated_dataset_v2/`, LLM-written messages
  with labelled intent, sentiment, language and order situation, split so held-out rows are dissimilar
  from training rows).
- **Isolation:** tests that create database rows remove them afterwards.

## 5. Entry and exit criteria

| | Criteria |
|---|---|
| **Entry** | Postgres and Redis running; schema migrated; database seeded; `venv` installed from `requirements.txt` |
| **Exit: automated suite** | 0 failing tests; every test mapped to a requirement (the generator fails otherwise); statement coverage of `backend/` at or above 90% (91.5% at last run) |
| **Exit: load** | 100% success and 0 responses with status 5xx on the burst test; rate limiter returns 429, not errors, past its limit |
| **Exit: performance** | Average end-to-end response time under 3 s (PR-1) measured with a **live** LLM, not only the mock |
| **Exit: evaluation** | Every figure quoted in the report reproducible from a script in the repository |

## 6. Performance and quality testing plan

| Requirement | Method | Acceptance | Status |
|---|---|---|---|
| PR-1 response time < 3 s | `scripts/measure_latency.py` against the running stack with Groq | mean < 3000 ms | Measured 30 Nov: default setting English 1.90 s, **Hindi 3.66 s (fails)**; low reasoning effort 0.98 s / 2.90 s |
| PR-2 retrieval latency | per-component timing in the harness | no fixed bound in SRS; report mean and p95 | to report |
| PR-3 / PR-4 accuracy, relevance | evaluation harness; intent-classifier comparison; `evaluation/retrieval_eval.py` (BM25 vs vector vs hybrid, alpha sweep, confidence signals) | report with confidence intervals where n allows | retrieval comparison **done** (`evaluation/RESULTS.md`); classifier to re-run on the full dataset |
| PR-5 / PR-7 concurrency, stability | `scripts/load_test.py` (50 requests, 10 workers) | 100% success, 0 5xx | measured earlier (p95 383 ms, default configuration); **re-run** |
| PR-6 cost vs baseline | fine-tuned model vs hosted model, cost per 1,000 queries | n/a until model deployed | **not measurable yet** |
| LLM answer quality | dataset v2 held-out set; base vs v1 adapter vs v2 adapter, scored by rule-based validators | report as a proxy, not human judgement | **pending the Colab run** |

## 7. Known gaps (also listed in the generated report)

- Colab/GPU cells (model loading, training, generation) have never been executed under test.
- The Redis rate-limiter script is tested against `fakeredis` running the real Lua, not a live Redis.
- Escalation API tests use in-memory SQLite, not PostgreSQL.
- `frontend/index.html` and `frontend/agent_console.html` have no automated UI tests.
- No human evaluation of response quality; automatic checks are a proxy.
- Labels in dataset v2 are the generator's intended intents on synthetic messages, not annotated real
  customer traffic.
- Requirements with no automated test (NFR-5, NFR-7, NFR-8, NFR-11, PR-1, PR-2, PR-5, PR-6, PR-7) rest on
  the other evidence named in the traceability matrix.

## 8. Remaining work before the final panel

1. ~~Full-stack smoke test (NFR-11)~~ done 29 Nov (`scripts/smoke_test.py`). It found an LLM-failure gap, now fixed (LIMITATIONS #22), and showed PR-1 is not yet demonstrated with a live LLM (#23).
2. Re-run the evaluation harness, load test and latency measurements with a live LLM.
3. Retrieval ablation and confidence-calibration analysis; regenerate the intent-classifier comparison
   on the completed dataset.
4. Run the dataset v2 Colab notebook and report base vs v1 vs v2.
5. Tests for the order-ownership check once implemented.
6. Regenerate `docs/TEST_REPORT.md` and quote its numbers in the report.

## 9. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Free-tier LLM quotas (200K tokens/day per model) | slows dataset generation and live evaluation | resumable generation split across models; evaluation scheduled around quota resets |
| GPU access is Colab free tier | the fine-tune/evaluate run can be interrupted | checkpoints to Google Drive each epoch; notebook resumes |
| Mock LLM mistaken for model quality | misleading results | stated in this plan, the report and every evaluation script that uses it |

## 10. How to run

```
docker compose -f docker/docker-compose.yml up -d postgres redis
python -m alembic upgrade head && python scripts/seed_db.py
python scripts/generate_test_report.py        # runs the suite, writes docs/TEST_REPORT.md + docs/test_cases.csv
python -m pytest tests -q                      # or just run the tests
python scripts/load_test.py                    # load / rate-limit phase (app + Postgres + Redis running)
```
