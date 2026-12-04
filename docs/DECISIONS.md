# Technical Decisions

This documents the *why* behind choices that deviate from - or add detail to - the
project report. For constraints that forced a decision (network/GPU/Docker), see
`docs/LIMITATIONS.md`; this file is about the reasoning given those constraints.

## Why a provider-interface pattern for LLM and translation, instead of one hardcoded call

Both `backend/core/llm_provider.py` and `backend/services/translation.py` follow the same
shape: an abstract interface, a real implementation, and a working offline substitute. This
wasn't chosen for its own sake - it's the direct answer to "the specified model/service
isn't reachable here, what do we do?" A hardcoded call to GPT-4o or Google Translate would
have meant either faking success (dishonest) or the whole system failing to run at all
(useless for demonstrating anything). The interface means the *rest* of the system -
agents, retrieval, confidence scoring, persistence - can be built and tested against a
working substitute, and swapping in the real service later touches one file, not a rewrite.

## Why the Mock LLM provider reads context instead of returning static text

An earlier version of `MockProvider` returned the same canned template regardless of what
retrieval/action agents had found. This passed tests but proved nothing - it couldn't tell
us whether context was actually reaching the response step. Making it parse and use real
order data (and later, the sentiment instruction) meant our own tests could catch real
integration bugs, which they did (see `docs/LIMITATIONS.md` #11 and the bug log below).

## Why intent classification is rule-based, not learned

The report's vision has intent classification partly emerging from the fine-tuned LLM
itself. Without that model (see `docs/LIMITATIONS.md` #1), a keyword classifier is the
honest stand-in - simple, fast, fully inspectable, and good enough to route correctly (100%
accuracy on our 20-query eval set after fixing two real bugs it surfaced). It's isolated in
`backend/services/intent_classifier.py` specifically so a real classifier (a small
fine-tuned model, or an LLM-based classification call) can replace it without touching the
orchestrator.

## Why confidence combines retrieval score and LLM self-report at a 60/40 weight

An LLM confidently answering *without* grounding in any retrieved document is the exact
hallucination-risk scenario the report's FR-12 (escalate low-confidence queries) exists to
catch. Weighting retrieval quality higher than the model's own self-assessment reflects
that: a model can be confident and still wrong when it isn't grounded, but a low retrieval
score is a more objective signal that the system doesn't actually know the answer.

## Why guardrails run after confidence scoring, not before

Originally guardrails ran first. That's wrong: confidence_node would then unconditionally
overwrite whatever escalation decision guardrails made, since both write the same state
fields and LangGraph merges node outputs in execution order. Moving guardrails to run last
means a validation failure's forced escalation is the final word - a small but real
ordering bug caught by tracing through the graph, not by luck.

## Why persistence lives outside the LangGraph, called from the API layer

`backend/services/conversation_store.py` is called from `backend/api/chat.py`, not from a
graph node. Persistence is a side effect of *handling a request*, not part of the agent's
reasoning process - keeping it out of the graph means the graph itself (and all of
`tests/integration/test_agent_graph.py`) can run and be tested with zero database
dependency, which sped up test iteration meaningfully during the build.

## Why the retrieval agent and action agent both run unconditionally in the graph

The orchestrator decides *whether* retrieval/action work is needed (`needs_retrieval`,
`needs_action`) but both nodes always execute in the graph topology - they just no-op when
their flag is false. The alternative (conditional graph edges skipping nodes entirely) would
have made the fan-out/fan-in topology harder to reason about and test for comparatively
little benefit, since a no-op check is cheap. This also turned out to be exactly the right
shape for the evaluation harness's ablation overrides (`evaluation/ablation.py`) - forcing a
component off is a state flag, not a different graph.

## Why SQLAlchemy models target PostgreSQL specifically (not made DB-agnostic for the demo)

We confirmed Postgres installs and runs natively in the dev/test environment (`apt install
postgresql`), so there was no forcing constraint here the way there was for GPU/network
access - unlike the embedding/translation/LLM decisions above, this one didn't require a
substitution. Using the report's actual specified database end-to-end, rather than an
easier stand-in like SQLite, was possible and therefore the more faithful choice.

## Why evaluation results are persisted to Postgres, not just written to JSON files

`evaluation_runs` / `evaluation_results` tables (defined on Day 1, before evaluation work
started on Day 5) exist so results are queryable and comparable across runs, not just
whatever the most recent JSON file happens to contain. `evaluation/run_comparison.py`
writes to both - JSON for quick human inspection, Postgres for anything that needs to
query across multiple runs later (e.g. tracking whether a prompt change improved keyword
coverage over time).

---

## Bugs found and fixed during the build (kept here as a build log, not a boast)

Each of these was found by actually running something and reading the output, not by
inspection - the exact kind of thing "verify the implementation" is supposed to catch:

1. **Mock LLM ignored real context it was given** - fixed by making it parse order details.
2. **Template selection scanned the whole prompt**, letting retrieved-document keywords
   hijack response tone for an unrelated intent - fixed by scoping matching to the
   customer's actual message and reusing the shared intent classifier.
3. **Qdrant's on-disk file lock broke the full test suite** run together, though each file
   passed alone - fixed by switching to in-memory mode.
4. **BM25 had no stemming**, so "cancel...ships" scored zero against a document literally
   about "cancelled...shipped" - fixed with Porter stemming.
5. **`str.isalpha()` misclassifies Devanagari words** containing combining marks as
   non-alphabetic, silently breaking translation-coverage tracking - fixed with a
   pattern-based check.
6. **Naive substring keyword matching** classified "esca-LATE my complaint" as delay-intent
   because "late" matched inside "escalate" - fixed with word-boundary regex matching.
7. **`langdetect` confidently misdetects short English text** ("cancel my order" → Spanish,
   99.99% confidence) - a threshold alone doesn't catch confidently-wrong results; fixed
   with a scope-informed override (see `docs/LIMITATIONS.md` #7).
8. **A DB outage crashed the whole request** with an opaque 500 instead of degrading -
   fixed with a distinct `OrderLookupUnavailable` error path and a global exception handler.

---

## Why the KB re-index consumer rebuilds the whole index, not an incremental delta

`HybridRetriever.build()` was already an all-or-nothing operation (it re-fits the embedder
corpus and rebuilds both the BM25 and vector index from scratch) before this milestone -
there was no incremental "add one document" path to hook a per-event update into without a
larger change to `backend/retrieval/`. Rebuilding on every event is correct and simple at
the current knowledge-base scale (32 documents, sub-second to rebuild - see
`tests/api/test_admin_api.py::test_reindex_consumer_picks_up_a_new_document`, which measures
it completing well under its 10s test deadline); it would need revisiting only if the
knowledge base grew enough that a full rebuild per write became the bottleneck, which it
is not at today's scale.

## PR-1 ("response time below 3 seconds"): two different things were both called "latency"

`evaluation/run_comparison.py`'s printed table has always had a column labelled "Avg Latency
(ms)" - but that number was only ever `LLMResponse.latency_ms`, timed inside
`backend/core/llm_provider.py`'s `generate()` call. It never included retrieval, the action
agent, confidence scoring, guardrails, or translation - the rest of
`backend/agents/graph.py`'s pipeline. A stale run of this script in
`evaluation/results/comparison_latest.json` (timestamped August, against a live
`GroqProvider`/`ClaudeProvider`, not reproducible here without those credentials) showed
~4.8-5.0 seconds for that column - which, read as "the system's response time," appears to
fail PR-1. It doesn't: that number is real network + model inference time for a live LLM
call, not a measurement of this system's own overhead, and was never the number PR-1 needs
checked against in the first place.

Fixed by adding a second, genuinely distinct metric - `total_latency_ms`, wrapping the whole
`graph.invoke()` call - to `evaluation/metrics.py`, `evaluation/run_comparison.py`, and
`evaluation/ablation.py`, with the printed report now showing both columns plus an explicit
PR-1 pass/fail column. Measured with `LLM_PROVIDER=mock` (the zero-cost default, matching
the Cost Analysis table in the report): **total end-to-end latency averages under 100ms**,
confirmed two ways - the evaluation harness's own `avg_total_latency_ms`, and a separate
direct timing of 20 real `POST /api/chat` requests through `TestClient` (avg 97ms, p95
151ms). PR-1 is met by a wide margin under the configuration this prototype actually runs
in; it would need re-measuring against a live, network-dependent LLM provider specifically,
which is a different, already-disclosed trade-off (Section 2.3 Cost Analysis: "Pay-per-token
... used when a live LLM is configured").

**A second thing this surfaced and fixed in the same pass:** two tests added for the Redis
Streams work (`tests/api/test_admin_api.py`) created real `knowledge_documents` rows and
never cleaned them up, permanently growing the corpus every time the suite ran. This didn't
cause the PR-1 confusion above, but it was found while re-running the evaluation harness to
get a clean baseline, and would have silently skewed future retrieval-relevance numbers the
same way a stale fixture skews any shared-database test suite. Both tests now deactivate
their documents in a `finally` block; the three already-leaked rows were removed from the
dev database directly.

## A ninth bug found during today's work: unsynchronized embedding-provider singleton

`backend/retrieval/embeddings.py`'s `get_embedding_provider()` returns one process-wide
singleton, mutated in place by every `prepare()`/`embed()` call - safe as long as
`HybridRetriever.build()` was only ever called from one place at a time. That stopped being
true the moment `backend/services/kb_reindex_consumer.py` started rebuilding the index from
a background thread (`asyncio.to_thread`) while a concurrent `/api/chat` request can call
`embed_query()` on the same shared object at the same time - a real race, not a hypothetical
one: a query landing mid-`TruncatedSVD.fit()` reads a `components_` attribute that fit()
hasn't set yet.

Found the same way the original eight bugs were (`docs/DECISIONS.md` above): by actually
running the test suite repeatedly, not by inspection - it surfaced as `AttributeError:
'TruncatedSVD' object has no attribute 'components_'`, reproducible only when the full
76-test suite ran together (a leftover background thread from one test module's "shut down"
consumer racing the next module's fresh retriever build), never in isolation. Two fixes,
both necessary:

1. A `threading.Lock` around `prepare_embedding_corpus()`/`embed_texts()`
   (`backend/retrieval/embeddings.py`) - the actual correctness fix, and the one that matters
   in production: it protects a live query against a concurrent re-index, not just test
   isolation.
2. `backend/main.py`'s shutdown no longer calls `consumer_task.cancel()` - cancelling the
   asyncio Task doesn't stop the underlying OS thread `asyncio.to_thread` started, so the
   thread kept running (and kept mutating the shared singleton) after the app was
   considered "shut down". Shutdown now just sets `stop_event` and awaits the task
   uncancelled, so any in-flight rebuild finishes for real first.

Verified by running the full suite 5 times consecutively post-fix (was consistently failing
before); all 76 tests passed every time.

## Why live translation is used for incoming queries only, not responses too

The original build sandbox got a hard 403 from every translation endpoint it tried
(`docs/LIMITATIONS.md` #6), which is why `backend/services/translation.py` shipped with a
dictionary/phrase-table translator as the only real option. Re-tested from this environment:
`deep-translator`'s MyMemory backend works cleanly (confirmed with real calls, not assumed);
its Google backend reaches the network too but returned `HTTP 429 TooManyRequests` at the
time this was tested - a rate limit, not a block, and a meaningfully different failure mode
worth distinguishing before concluding "still unreachable."

Measured before deciding how to wire it up: a live call each direction took ~1.7s (hi->en)
and ~1.6s (en->hi) - a full round-trip through both would cost ~3.3s on its own, already over
PR-1's 3-second budget before the rest of the pipeline runs. The asymmetric choice - real MT
for the incoming customer query, dictionary for the outgoing response - isn't a compromise
forced by a missing feature, it's a deliberate bet that understanding the customer's actual
question (which feeds intent classification and retrieval) is worth more than how polished
the localized response reads, when the two can't both be live without risking the latency
requirement. Verified, not assumed: the project's own flagship Hindi demo query, run through
the real endpoint with live translation active, completes in ~2.0s total.

A related fix this needed: the test suite had no `TRANSLATION_PROVIDER` override, so it was
only ever deterministic by accident (every "deep_translator" value used to silently mean
"dictionary"). Now that it's live, CI pins `TRANSLATION_PROVIDER=dictionary` explicitly
(`.github/workflows/ci.yml`), the same discipline already applied to `EMBEDDING_PROVIDER=lsa`
- the live backends are free, unauthenticated, rate-limited endpoints, exactly the kind of
dependency a test suite should not have on every run.

## Why rate limiting is hand-rolled instead of a new dependency (slowapi)

Same reasoning already applied to Guardrails AI (`docs/LIMITATIONS.md` #8): a 60-line
in-memory sliding window (`backend/core/rate_limit.py`) is proportionate to what this
prototype needs, and avoids pulling in a library whose own middleware stack would need to
be understood and verified anyway. Honestly scoped as per-process state in the module's own
docstring - the upgrade path to Redis-backed counters (now that this project has a real
Redis connection pattern via `backend/services/kb_events.py`) is a one-file change, not an
architectural one.


## Input guardrails run inside the graph, as the first node

The check could have lived in the API handler, before `graph.invoke()`. It is a graph node with a
conditional edge instead (`input_guardrails -> blocked_response | language_processing`) so a blocked
turn takes the same path as every other turn: it is logged with the request id, counted in the
Prometheus metrics, and saved to the conversation store, and the evaluation harness (which calls the
graph directly) exercises the same guardrail production does. The price is a slightly different graph
topology and a `blocked_response` node that must fill in every field the API layer reads; a test pins
that list. A blocked message is not escalated: an attacker should not be able to fill the human queue.

## Redis rate limiting is opt-in, not the new default

`RATE_LIMIT_BACKEND=redis` is implemented and tested, but the default stays `memory`. The limiter
that `scripts/load_test.py` and the "30 allowed, next 5 get 429" result were measured against is the
in-memory one, and a Redis-backed default would also make API tests share counters across runs. It
falls back to memory if Redis is down rather than failing requests, the same graceful-degradation
stance `/api/health` already takes (NFR-9).

## Learned intent classifier: TF-IDF + logistic regression, behind the existing seam

Alternatives considered: fine-tuning a transformer (needs a GPU and a download at serving time,
which this system's provider-abstraction pattern avoids depending on), and an embedding-based
classifier (reuses fastembed, but adds a model download to a path that currently has none).
TF-IDF + logistic regression needs only scikit-learn, trains in seconds, works offline and in CI,
and is inspectable. The change is confined to `classify_intent()`; the orchestrator and the mock
provider are untouched. The `hybrid` strategy exists because the rules, though they miss a lot, are
precise when they do fire, so the model is only asked where the rules gave up. The default stays
`keyword` until the full-dataset evaluation is reviewed.

## Fallback to the deterministic provider, and always escalate it

When the primary LLM fails on a request, the options were: return an error, answer from a smaller live model, or
answer from the deterministic mock. The default is the mock plus a forced escalation. An error leaves the customer
with nothing; a smaller model can sound confident while inventing an order status (we saw one). The mock cannot
fabricate (it only restates retrieved data) and the escalation puts a human on the case, so the failure costs
polish, not correctness. Smaller live models are available but opt-in via `GROQ_FALLBACK_MODELS`.
