# Known Limitations

This document is referenced from ~20 places in the codebase. Every limitation below was
**discovered and verified empirically** during the 6-day build - none are assumptions.
Where a constraint was tested, the test is described so it can be re-verified.

---

## 1. No fine-tuned LLM (the report's core research claim is not evaluated here)

**What the report specifies:** a LoRA fine-tuned Llama 3 8B as the primary model, trained
on a 1000-entry annotated dataset over ~334 GPU-hours on a Colab A100.

**What's actually true of this environment:**
- No GPU is present (`nvidia-smi` returns "not found").
- No network route to `huggingface.co` exists (confirmed via direct connection test - DNS
  resolves, the TCP connection itself is refused/blocked by the network allowlist), so even
  downloading the base model weights isn't possible here.
- 334 GPU-hours is not a 6-day-prototype-compatible activity in *any* environment, GPU
  access or not.

**What we built instead:** the full fine-tuning *pipeline* is real and complete -
`finetuning/generate_dataset.py` (runs, produces a real 150-entry labeled dataset),
`finetuning/lora_config.py` (real PEFT configuration), `finetuning/train.py` (syntactically
verified, correct HuggingFace Transformers + PEFT + TRL API usage, but never executed).
Running `train.py` on a real GPU machine with HuggingFace access requires no code changes,
only a different environment.

**What this means for the evaluation results:** `evaluation/run_comparison.py` and
`evaluation/ablation.py` compare *grounding strategies* (no retrieval / retrieval only /
full system) using whichever `LLM_PROVIDER` is configured - not the report's original
GPT-4o-vs-fine-tuned-Llama comparison. The methodology is real; the specific models being
compared are not the ones in the original research question.

---

## 2. LLM provider: Mock by default, Claude available, GPT-4o/Llama not reachable

This sandbox has network access to `api.anthropic.com` but **no `ANTHROPIC_API_KEY` is
present** (confirmed via `env | grep -i anthropic` - empty), and no route to OpenAI's API or
a hosted Llama endpoint exists in the network allowlist either.

`backend/core/llm_provider.py` implements a provider interface with:
- **`MockProvider`** (default): deterministic, template-based, but genuinely reads
  retrieved order/context data into its response - not a static canned answer. Used for all
  testing and CI in this environment.
- **`ClaudeProvider`**: real Anthropic API calls. Works immediately once `ANTHROPIC_API_KEY`
  is set in `config/.env` and `LLM_PROVIDER=claude` - no other code changes needed.
- **`LlamaProvider`** / **`GPT4oProvider`**: scaffolds documenting the exact interface a
  real deployment would implement. Raise `NotImplementedError` if selected.

**Try it yourself:** set a real key and re-run `evaluation/run_comparison.py` - the same
harness works unchanged against a live model.

---

## 3. No Docker daemon in the original build/test sandbox — since resolved

`docker --version` returned "not found" in the environment this project was originally
built in. Dockerfiles and `docker-compose.yml` were written to be correct (standard,
unremarkable multi-stage Python + Postgres + Redis compose setup) but untested by their
author - verified only indirectly, by running the equivalent services natively
(`apt install postgresql redis-server`).

**Update:** this has since been run for real, end-to-end, on a Windows laptop via Docker
Desktop (WSL2 backend) - `docker compose up --build` succeeded on the first real attempt,
bringing up Postgres, Redis, and the backend cleanly, with the API responding correctly to
live requests including the Hindi demo scenario. The Prometheus and Grafana services added
afterward follow the same pattern and structure as the verified services, but haven't yet
been confirmed rendering correctly in a browser the way the core API path has.

---

## 4. Vector search: real pretrained embeddings where reachable, statistical fallback otherwise

**What the report specifies:** `sentence-transformers` or `fastembed` with a pretrained
model (`BAAI/bge-small-en-v1.5`).

**The original constraint:** the AI sandbox this project was first built in has no network
route to `huggingface.co` (confirmed via direct connection test - DNS resolves, the
connection itself is blocked). That is a property of *that one environment*, not of the
system in general - a normal machine with regular internet access can reach it fine.

**What's actually built:** `backend/retrieval/embeddings.py` implements a provider
abstraction (`EmbeddingProvider`), matching the same pattern as the LLM provider:
- **`FastEmbedProvider`** (default): real pretrained embeddings via `fastembed` (ONNX-based
  - deliberately not `sentence-transformers`, which pulls in a full CUDA-enabled PyTorch
  build irrelevant for CPU inference and previously exhausted the original sandbox's disk
  quota on first attempt). Requires network access to huggingface.co on first use.
- **`LSAEmbeddingProvider`** (automatic fallback): TF-IDF + Truncated SVD, fit fresh on the
  actual knowledge base corpus every time the index builds - no external downloads. Used
  automatically, with a logged warning, if `FastEmbedProvider` fails to initialize.

**On a machine with normal internet access** (confirmed: this includes the Windows laptop
this project has since been run on, where Docker image pulls succeeded without issue),
`EMBEDDING_PROVIDER=fastembed` (the default) should just work, giving real semantic
embeddings rather than the statistical substitute. The LSA fallback remains in place so the
system degrades gracefully rather than crashing wherever network access is restricted -
CI (`.github/workflows/ci.yml`) deliberately forces `EMBEDDING_PROVIDER=lsa` for
determinism and speed, independent of whether the CI runner's network happens to cooperate.

---

## 5. Vector store: Qdrant in in-memory mode, not on-disk or server-backed

Qdrant's local mode supports on-disk persistence, but every caller in this codebase already
does a full index rebuild from Postgres on startup (app startup, `scripts/build_index.py`,
each evaluation run) - so on-disk persistence provided no benefit at this corpus size, and
its exclusive file lock caused a real, reproducible `RuntimeError` when running the full
test suite (multiple test modules opening the same on-disk path). Switched to `:memory:`
mode, which eliminated the issue entirely rather than working around it.

---

## 6. Translation: real live MT for incoming queries, dictionary for responses

**What the report specifies:** live translation via an external service (implied by
"Translation (if needed)" in the block diagram; `deep-translator` is listed in the tech
stack).

**Original constraint (no longer universal):** every common translation endpoint tested
403'd from the original build sandbox: `translate.googleapis.com`, `api.mymemory.translated.net`,
`libretranslate.com`, `translate.google.com`. That was a property of *that one sandbox's*
network allowlist, not of the system in general - re-tested from this environment (a normal
machine with regular internet access) and `deep-translator`'s MyMemory backend works cleanly;
its Google Translate backend reaches the network too but was observed rate-limited (HTTP 429,
a real but different failure mode than a hard block) at the time this was tested.

**Update - wired up for real:** `backend/services/translation.py` now calls a live MT API
(`MyMemoryTranslationProvider`, the new `TRANSLATION_PROVIDER=deep_translator` default;
`GoogleTranslateProvider` is a working alternative) for the **incoming** customer-query
direction (hi -> en) only. Every live call is time-bounded
(`TRANSLATION_TIMEOUT_SECONDS`, default 2.5s) and falls back to the original
dictionary/phrase-table translator per-call on any timeout or failure - this can never make
a request slower than the old dictionary-only path was, only occasionally slower up to the
timeout, and it never raises into the agent graph.

**Why the response-localization direction (en -> hi) deliberately stays on the dictionary
translator:** a measured round-trip through both directions live takes ~3.3 seconds combined
(1.7s query translation + 1.6s response translation) - on its own, over PR-1's 3-second
response-time budget, before the rest of the pipeline even runs. Understanding the customer's
actual question (which drives intent classification and retrieval) matters more than the
wording of a response already grounded in retrieved data, so that direction gets the real API
call; localization keeps the same dictionary/phrase-table behavior documented below, now by
deliberate design rather than by constraint. Verified end-to-end with live translation active:
the project's own flagship Hindi demo query completes in ~2.0 seconds total, still comfortably
under PR-1; English-only queries are completely unaffected (~90-100ms, unchanged).

**Response localization (en -> hi) still uses dictionary substitution, as before:**
Dynamically generated response text (with real order IDs, dates, product names) can't be
phrase-matched, so it falls back to word-by-word substitution, which is grammatically rough.
This is visible and honest in the demo output - see `docs/DEMO.md`.

**A separate, distinct bug this surfaced and fixed (original build):** `str.isalpha()`
returns `False` for Devanagari words containing combining marks (Unicode category Mn, e.g.
the virama), which silently broke word-coverage tracking for genuinely untranslated words.
Fixed with a pattern-based check instead; regression test in `tests/unit/test_translation.py`.

**What's honestly still missing:** response localization is not live-translated (by design,
to protect PR-1 - see above). The live backends are free, unofficial, unauthenticated
endpoints (no API key, no SLA) - a real commercial MT subscription (Google Cloud Translation
API, Azure Translator) would be the production-grade choice and is a one-class swap behind
the same `TranslationProvider` interface, not an architectural change.

---

## 7. Language detection (`langdetect`) has two distinct, verified failure modes

1. **Low-confidence on romanized Hindi ("Hinglish").** The project PPT's own demo phrase,
   written in Latin script - `"Mera package delay ho gaya hai, kya mujhe refund mil sakta
   hai?"` - is detected as **Swahili at 57% confidence**, not Hindi. Devanagari-script Hindi
   is detected correctly at 99.99% confidence. The demo (`docs/DEMO.md`) uses Devanagari
   script for this reason - it's not a cosmetic choice, it's the only reliable input for the
   language-detection step to work as designed.

2. **Confidently wrong on short ASCII/English text.** More dangerous than #1 because a
   confidence threshold alone doesn't catch it: the short English phrase `"cancel my
   order"` is detected as **Spanish at 99.99% confidence**. Mitigated in
   `backend/services/language.py`: since this system's supported scope is explicitly
   English and Hindi (and Hindi is never ASCII-only text), any ASCII-dominant text detected
   as a language outside that scope is treated as a misdetection and corrected to English.
   This is a scope-informed correction, not a general fix for `langdetect`'s accuracy.

Both are covered by regression tests in `tests/unit/test_language_detection.py`.

---

## 8. Guardrails: hand-written validators, not the Guardrails AI library

The Guardrails AI library is a substantial dependency with its own DSL and, for many
validators, its own LLM calls. `backend/guardrails/validators.py` implements the same
*pattern* (structural checks: empty/oversized responses, system-prompt leakage, PII-shaped
content, a blocked-phrase list) with plain Python, which is proportionate to a 6-day
prototype. The interface is what matters architecturally - swapping in real Guardrails AI
`Guard` objects means replacing this function's body, not any of its callers.

---

## 9. Redis Streams event-driven re-indexing — implemented

**Update:** this gap is closed. `backend/services/kb_events.py` publishes to a `kb:updates`
Redis Stream on every committed write to `knowledge_documents` (create/update/deactivate,
via the new `backend/api/admin.py` endpoints), and `backend/services/kb_reindex_consumer.py`
runs as a background asyncio task (started in `backend/main.py`'s lifespan handler) that
reads the stream via a consumer group and calls `HybridRetriever.build()` on the same
retriever instance the agent graph already holds a reference to - so a running server picks
up a knowledge-base change without a restart. A failed rebuild leaves its message
un-acknowledged (redelivered on the next read) rather than silently dropped; a publish
failure (Redis down) is logged and swallowed so it can't turn a successful document write
into a failed admin request. `scripts/build_index.py` remains as the manual/cold-start path
it always was - this is additive, not a replacement.

**What's still manual:** the knowledge-base *content* itself (Section 5.4: expanding beyond
32 documents) - this closes the automation gap for re-indexing *after* a write, not content
authoring.

---

## 10. Evaluation dataset: 150 template-generated entries, not 1000 manually curated

The report describes synthesizing 1500 raw pairs via GPT-4o and manually curating down to
1000. We generated 150 entries programmatically (`finetuning/generate_dataset.py`) from
5 phrasing templates per intent category, with answers grounded in the actual knowledge
base content (not invented). This is large enough to produce a real train/validation/test
split and exercise the full annotation schema (intent/sentiment/difficulty/answer), but it
is template-based, not hand-curated - some query/answer pairs are topically related rather
than tightly matched (an answer is sampled from same-category KB documents, not
individually written per query).

---

## 11. Ablation study: 3 of 5 rows implemented for real, 2 marked not-applicable

`evaluation/ablation.py` implements `without_sentiment`, `without_rag`, and
`without_multiagent` as real, measurable ablations. `without_fine_tuning` and
`without_feedback_loop` are reported as not-applicable rather than fabricated, because
neither the fine-tuned model (#1) nor the feedback loop (#9) exist to be ablated in this
prototype.

**A finding we deliberately left visible rather than smoothed over:** `without_rag` shows
~0% drop in keyword-coverage in the ablation output. This is real and explained in the
script's own output: `MockProvider` incorporates retrieved *order* context into its
response but does not weave retrieved *document* content into its templated text, so
disabling retrieval correctly zeroes out the separately-tracked Retrieval Relevance metric
without changing the mock's canned wording. A live LLM provider would show a keyword-
coverage drop here too.

---

## 12. Sandbox-only: background services don't persist across tool-call boundaries

This is specific to the AI coding sandbox used to build this prototype and **not relevant
to your own machine or a real deployment** - included here only so the development history
in this conversation makes sense. Postgres and Redis, once started via `service start`,
were found not to persist as running processes across separate tool invocations (though
their on-disk data always did persist and was verified intact after restarts). On a normal
server, in Docker Compose, or via systemd, both run as ordinary long-lived services with no
such issue.

---

## 13. Security hardening: real but scoped, not a full production pass

Section 5.4 scopes a "production security hardening pass" as remaining future work. Two of
its three named pieces are now implemented for real, not stubbed:

- **API-key auth** (`backend/core/security.py`): the new admin API
  (`backend/api/admin.py`) refuses every request with 503 until `API_KEY` is set (secure by
  default for a brand-new write surface), then requires it via `X-API-Key`. `POST /api/chat`
  stays open unless `API_KEY` is set, preserving every existing test and the demo client's
  current behaviour exactly - setting it opt-in-hardens the same running code, the same
  pattern this project already uses for its LLM/embedding/translation providers.
- **Rate limiting** (`backend/core/rate_limit.py`): a hand-rolled in-memory sliding window
  on `/api/chat`, 30 requests/minute per client IP by default (`RATE_LIMIT_PER_MINUTE`).

**Update - load test now run:** `scripts/load_test.py` fires 50 concurrent `POST /api/chat`
requests (10 workers) against the real app, Postgres, and Redis. Result: 50/50 succeeded,
avg 288ms / p95 383ms, zero 5xx - PR-5 and PR-7 both pass. A second phase confirms the rate
limiter itself degrades gracefully under a burst exceeding its budget (30/30 allowed, the
next 5 correctly get 429, zero crashes) rather than failing open or taking the server down.

**Update - Redis-backed limiter:** `RATE_LIMIT_BACKEND=redis` now moves the window into Redis
(`RedisSlidingWindowRateLimiter`: an atomic Lua check-and-record on a sorted set, timed by Redis's
own clock), so the limit holds across replicas; verified with two limiter instances sharing one
Redis (combined total = the limit, where per-process counters admit 2x). It falls back to the
in-memory limiter, with a logged warning, if Redis is unreachable. The default is still `memory`:
it keeps the single-instance behaviour `scripts/load_test.py` was measured against. Tested
against `fakeredis` executing the real Lua script, **not yet against a live Redis server**.

**What's honestly still missing:** with the default `memory` backend this is per-process state, so
it under-counts across multiple backend replicas. No
session/user-level authentication (API-key auth is a single shared secret, not per-user
identity). The load test above is a single-machine, in-process burst test, not a sustained,
multi-hour, multi-host load test - a further-scaled version of it remains Section 5.4 future
work if a production deployment is pursued.

---

## 14. PR-1 (response time < 3s): the evaluation table's "latency" column was LLM-only

**Update:** clarified and fixed. See `docs/DECISIONS.md` for the full account - in short,
`evaluation/run_comparison.py`'s "Avg Latency (ms)" column measured only the LLM provider's
own `generate()` call, not the full request. A stale result file showing ~5s for that column
(from a live LLM provider, not reproducible here) looked like a PR-1 failure but wasn't
measuring what PR-1 asks about. The harness now reports both figures plus an explicit PR-1
pass/fail; true end-to-end latency (measured two independent ways) averages under 100ms
against the default zero-cost configuration.

---

## 15. Test coverage - measured for the first time, not previously a tracked number

Not report-scoped either - the report (Section 1.9) cites a test *count* (57 tests at the
time it was written; 87 as of this update) but never a coverage percentage, since nothing
measured one. `pytest-cov` (added to `requirements.txt`) now gives a real, reproducible
figure: `python -m pytest tests/ --cov=backend --cov-report=term` reports **90% statement
coverage across `backend/`** (1373 statements, 139 missed). The bulk of what's uncovered is
expected, not neglected: `backend/core/llm_provider.py`'s `ClaudeProvider`/`GroqProvider`/
`LlamaProvider` code paths require a live API key or a real fine-tuned checkpoint neither
available in this environment (`docs/LIMITATIONS.md` #1-2) - `MockProvider`, what the test
suite actually exercises, is fully covered. `evaluation/*.py` (the comparison and ablation
harnesses) are intentionally excluded from this figure - they're standalone scripts run
manually, not code the automated test suite imports or is meant to exercise.

## 17. Health check didn't check anything health-related - not report-scoped, a real gap

Not in the report or any WBS item - found while looking for genuine gaps beyond the report's
own list. `GET /api/health` only ever checked that the in-memory agent graph existed, which
becomes true once at startup and stays true forever regardless of what happens afterward. It
would have reported `{"status": "ok"}` with Postgres or Redis completely down. Verified, not
assumed: stopped the Redis container outright and hit the (old) endpoint - it reported "ok".

Fixed in `backend/api/health.py`: real `SELECT 1` / `PING` checks against both dependencies
on every call. Re-verified the same way: with Redis stopped, the endpoint now correctly
reports `{"status": "degraded", "database": "ok", "redis": "unreachable"}` - still HTTP 200,
deliberately, since this system is built to degrade gracefully rather than fail closed when
either dependency goes down (NFR-9; see the file's own docstring for the full reasoning on
why 503 is reserved for "agent graph not built yet" specifically). A Docker healthcheck
(`docker/docker-compose.yml`) now points at this endpoint, using `urllib` rather than adding
`curl` as a new image dependency.

## 16. Request correlation IDs - not report-scoped, added for real observability

Not in the report or any WBS item - found missing while working on today's other updates,
in a system whose own Section 1.1 calls out "observability and evaluation as first-class
deliverables." Every log line across the entire multi-agent pipeline is structured JSON
(NFR-10) but had no shared identifier tying one customer interaction's logs together across
language detection, orchestration, retrieval, action lookup, response generation, confidence
scoring, and escalation - correlating them meant guessing from timestamps.
`backend/core/request_context.py` binds a `request_id` via structlog's contextvars
integration once per request, which every existing `logger.info(...)` call site then
includes automatically (verified: zero changes needed anywhere else in the codebase),
returned to the caller as the `X-Request-ID` response header. An incoming `X-Request-ID` is
honored rather than overwritten, so a caller with its own trace id gets it threaded through
this system's logs too.

---

## Summary table

| # | Report spec | What's real here | What's simulated/scoped-down |
|---|---|---|---|
| 1 | Fine-tuned Llama 3 8B | Full pipeline code, dataset generator | Training never executed (no GPU/HF access anywhere this has run) |
| 2 | GPT-4o + fine-tuned Llama | Claude works with a real key; Mock always works | Llama/GPT-4o adapters are scaffolds |
| 3 | Docker deployment | **Verified working end-to-end** on a real Windows machine (Docker Desktop/WSL2) | Prometheus/Grafana added afterward, same pattern, less independently verified |
| 4 | Pretrained sentence-transformer embeddings | **Real fastembed embeddings** by default, on any machine with normal internet access | Falls back to LSA (weaker) only where huggingface.co is unreachable |
| 5 | Qdrant vector DB | Real Qdrant client, real vector search | In-memory mode, not on-disk/server |
| 6 | Live translation API | **Real live MT** (MyMemory, Google) for incoming hi->en queries, verified reachable from this environment | Response localization (en->hi) stays dictionary-based by design, to protect PR-1 |
| 7 | Language detection | Real langdetect, with two documented failure-mode fixes | Scope-limited to en/hi |
| 8 | Guardrails AI | Real structural validation | Hand-written, not the full library |
| 9 | Redis Streams auto-reindex | **Implemented**: real event publish + consumer group rebuild | — |
| 10 | 1000-entry curated dataset | Real 150-entry generated dataset | Template-based, not hand-curated |
| 11 | 5-row ablation study | 3 real ablations | 2 honestly marked not-applicable |
| 12 | Prometheus + Grafana | Real 13-panel dashboard, real metrics from actual requests | Not independently browser-verified (see #3) |
| 13 | Production security hardening | **Real** API-key auth + in-memory rate limiting + a passing load test (PR-5/PR-7) | Single-process only; no per-user auth; no sustained multi-host load test |
| 14 | PR-1: response time < 3s | **Clarified + measured**: true end-to-end latency ~90-100ms | Live-LLM-provider latency (network-dependent) not separately re-measured |

## 18. Input guardrails: a heuristic filter, not proof of prompt-injection safety

`backend/guardrails/input_validators.py` screens every customer message before it reaches the
model, as the first node of the graph. It blocks the common, low-effort attacks: "ignore your
previous instructions", requests to reveal the system prompt, role-play jailbreaks ("you are now
DAN", "developer mode"), fake chat-template tokens (`<|im_start|>`, `[INST]`, a line starting
`system:`), the same override attempt in Hindi, and hidden bidi/zero-width characters. A blocked
message never reaches retrieval or the LLM; the customer gets a fixed reply asking them to
rephrase (`guardrail_blocked: true` in the response, counted in
`support_input_guardrail_blocks_total`).

Deliberately narrow, so real customers are not refused: "please ignore my previous instructions
about the address" passes (it targets the *customer's* instructions), as do all 20 evaluation
queries. **What this does not do:** it will not stop a paraphrased or obfuscated attack, an attack
carried in retrieved document text, or anything in a language other than English and Hindi. It is
one layer; the others are the grounding instruction in the system prompt, the output guardrails,
and that the model has no tool that acts on a customer's behalf. Known trade-off: a message that
*starts a line* with `system:` is treated as role spoofing and blocked.

**A bug this surfaced, fixed:** the output guardrail was being called with `system_prompt=""`, which
made its leak check unreachable, so the report's "leaked system instructions" check never ran in
production. It now receives the real system prompt and also flags any single verbatim sentence of
it, not only the whole prompt (`tests/unit/test_input_guardrails.py::TestOutputLeakCheckIsActuallyActive`).

## 19. Escalation queue - the human side of the handoff

Escalated responses were always written to the `escalations` table, but nothing could read them.
`GET/PATCH /api/admin/escalations` (API-key gated, 503 until `API_KEY` is set) now list open
tickets oldest-first, show the full conversation behind one, and mark it resolved or reopen it;
`frontend/agent_console.html` is a small console over those endpoints. **Honestly not built:**
assignment to a named agent, notes on a ticket, notifications, and any reply path from the agent
back to the customer. Resolving a ticket records that a human dealt with it; it does not message
the customer. The endpoint tests run on in-memory SQLite, not Postgres.

## 20. Intent classification: the keyword rules do not generalise; a learned model is available

The orchestrator's keyword rules (`backend/services/intent_classifier.py`) were written around the
20 evaluation queries and score 100% on them, which is not independent evidence. On a separate set
of LLM-written customer messages (dataset v2) they agree with the intended intent far less often,
and most misses fall to `general`, which skips retrieval and the order lookup. The per-intent
numbers and confusion matrices are in `evaluation/results/intent_classifier_eval.json`.

`scripts/train_intent_classifier.py` trains a TF-IDF + logistic-regression model on dataset v2 and
compares three strategies on held-out rows (`INTENT_CLASSIFIER=keyword|learned|hybrid`). The
`hybrid` strategy keeps the rules where they find a specific intent and uses the model only where
they would have said `general`; it keeps every one of the 20 hand-written queries correct. If the
model file is missing or unreadable, every strategy falls back to the rules.

**What this does and does not show:** the labels are the dataset generator's *intended* intents on
*LLM-written* messages, not human-annotated real customer traffic. A gain here shows the model
generalises across phrasings; it is not a claim about production accuracy. Hindi and Hinglish
messages are classified on their English normalisation, so they inherit any translation error.
Hyperparameters were chosen on the validation split only; reported test numbers come from a model
fitted on train only, while the shipped artifact is refitted on train + validation.

## 21. Order privacy: opt-in email verification, a weak secret by design

By default (`ORDER_VERIFICATION=off`) anyone who types an order ID is shown that order's product,
status, dates and refund state, and order IDs are short and sequential (ORD10001, ORD10002, ...),
so the open demo is an enumeration and privacy hole. The earlier hardening pass (API key, rate limit)
did not address it. `ORDER_VERIFICATION=email` closes it: the customer must give the email address on
the order, either in the `customer_email` request field or written in a message, before any detail is
disclosed. It also works across turns ("where is ORD10007?" -> "please confirm the email on the
order" -> "it's rohan.verma@example.com"): the order ID is recovered from the customer's earlier turns.

Two properties are tested rather than assumed: verification is requested **before** the database is
consulted, and a non-existent order and an existing order with the wrong email produce the identical
outcome and the identical reply, so the bot cannot be used to discover which order IDs exist. The stored
email is compared inside the database layer and never enters the agent state, the prompt or the response.
Mutation-tested: making the ownership check always return true fails 5 tests, including the ones that
assert no order detail appears in the reply.

**What this does not do:** an email address is a weak secret. Names plus a common domain are guessable,
so this stops casual disclosure and scripted ID-sweeping, not someone who already knows the victim's
address; the rate limiter bounds guessing but does not remove it. Real authentication (a logged-in
session tied to the account) would replace this check. Verification state is not remembered between
messages, so a customer who verified in one message and asks a follow-up without repeating the email is
asked again. The fine-tuned model was not trained on the two verification prompts, so with a fine-tuned
provider the behaviour of this feature is unverified. It is off by default to keep the open demo and its
tests unchanged.

## 22. LLM failure handling: found by running the real stack, not by the test suite

Running the deployed stack with the live LLM's daily quota exhausted showed that **every customer message
returned HTTP 500 and `/api/health` still reported "ok"**. `get_llm_provider()` only fell back to the mock
when a provider could not be *created*; a provider that failed on a *request* (rate limit, outage, timeout)
was never caught, so the provider docstring's promise of an automatic fallback held only at startup.

Now `FallbackProvider` (used by the running app via `build_resilient_provider()`) tries the primary, then any
models in `GROQ_FALLBACK_MODELS`, then the deterministic mock, which cannot fail. A reply that came from the mock
is **escalated to a human with reason `llm_unavailable`**: it can read the order data but cannot answer policy
questions, so it is never passed off as a normal answer. Fallback models are opt-in (empty by default), because a
smaller model invented an order status in our side-by-side test. `/api/health` reports `llm: ok | degraded |
unknown` from the last real call (no extra LLM spend), and `support_llm_fallbacks_total` plus a dashboard panel
count it. Verified on the real deployment: with the LLM failing, the same request went from HTTP 500 to HTTP 200,
grounded in the order, escalated, health `degraded`.

**What this does not do:** it does not make a degraded answer good. The customer gets the canned mock wording
(for Hindi, the dictionary translation of it) and a human follow-up. It also does not bound latency: a provider
that *hangs* costs up to `LLM_TIMEOUT_SECONDS` (30 s by default) before the fallback runs, which would break
PR-1 for that request. Lower the timeout for a demo.

**Shared quota is an operational risk.** The free Groq tier allows 200K tokens a day per model, and one
chat costs about 1-1.5K, so roughly 150 live chats a day. Dataset generation, load tests and demos all draw on it.
Do not run generation or load tests against the demo model near a demo. `GROQ_REASONING_EFFORT=low` (opt-in) should
reduce both latency and quota use for the reasoning models; it is **not yet measured on the demo scenarios**, so it
is off by default.

## 23. PR-1 (response time < 3 s) with a live LLM is NOT yet demonstrated

The report's figure (average 2296 ms, max 2815 ms for the Hindi demo) was measured earlier. On 29 Nov, single
smoke-test samples against the deployed stack with the live model were 3.12 s (English order query) and 3.97 s
(Hindi flagship), i.e. over budget; a follow-up latency run was invalidated because the model's daily quota ran
out partway and requests silently fell back to the mock (the counter showed 8 fallbacks). So there is currently
**no clean live-LLM latency measurement**. It must be re-measured on fresh quota, spaced under the 8,000
tokens-per-minute limit, before the report quotes a PR-1 pass. Latency also varies run to run (Groq queueing,
translation calls), so report mean, p50 and p95, not one figure.

## 24. Confidence-gated escalation cannot fire with a live LLM (found 30 Nov, NOT yet fixed)

Retrieval scores are min-max normalised within each query's own candidates, so the top hybrid score at
alpha 0.5 is never below 0.5, however irrelevant the documents. Live providers report a fixed 0.75, so
confidence is at least 0.6 x 0.5 + 0.4 x 0.75 = 0.60, above the 0.55 escalation threshold. Measured over 966
queries including off-topic ones: minimum 0.600, zero escalations. Off-topic questions are routed to
`general`, which skips retrieval and scores 0.75. The tests missed it because the mock provider reports
lower hints. Until fixed, a live deployment escalates only on an output-guardrail failure or an LLM failure,
and the report's description of confidence-gated escalation does not hold for it. Evidence and candidate
signals: `evaluation/RESULTS.md` section 2.

**Update 30 Nov:** `HYBRID_ALPHA=0.7` and `GROQ_REASONING_EFFORT=low` are now defaults. This raises the confidence floor in #24 to 0.72; escalation still does not fire and is still not fixed.

**Update 4 Dec (opt-in fix, OFF by default):** two settings now exist. `ESCALATION_MIN_SIMILARITY=0.60` escalates
a query whose best document has raw cosine similarity below 0.60 (reason `no_relevant_knowledge`); this uses an
absolute signal, which the per-query-normalised score cannot provide. On the evaluation set it caught every
off-topic query (but that set is small and easy: 15 queries) and wrongly escalated about 1.2% of in-scope ones.
It only works with the bge-small embeddings the cut was chosen on (it is disabled for the LSA fallback).
`REPLY_FACT_CHECK=on` replaces a reply that contains a number not found in the customer message, history,
retrieved policy or order record, or that states a different order status from the record (reason
`reply_fact_check_failed`). It cannot catch wrong advice that has no number or status, and it can hold a correct
reply. With both left at their defaults the behaviour described above is unchanged. Not yet measured against a
live LLM over a full run: enable them only after trying your demo messages.

## 25. Not hosted in the cloud (tried 4 Dec)

Attempted free hosting on Hugging Face Spaces with a single-container build (`deploy/hf_space/`: the app plus its own
Postgres and Redis). The Docker option required payment for our account; the free ZeroGPU option started Postgres,
the retrieval index and the Groq connection but then failed on a port conflict inside the ZeroGPU wrapper (app bind on
7861), which we could not resolve. The same build passes locally as an unprivileged user and as root. Oracle Cloud's
free VM would run the normal `docker/docker-compose.yml` unchanged but needs a card for signup. The demo therefore
runs on the project laptop (Docker Compose) and, if a public link is needed, through a temporary tunnel
(`cloudflared tunnel --url http://localhost:8000`). The backend now also serves the demo pages at `/` and `/console`.

**Update 4 Dec (human hand-over, fixed):** a live test showed a customer asking for a person ("I want to talk to a
human agent") received a reply promising one while no ticket was created. `backend/guardrails/handoff.py` now detects
explicit requests (English and Hindi) and escalates with reason `customer_requested_human`; on by default,
`HUMAN_HANDOFF=off` disables it. The detector is a narrow pattern match, so unusual phrasings can be missed. A live
test also showed the similarity rule above wrongly escalated a Hindi order query; replies backed by a real order
record are now exempt from it.
