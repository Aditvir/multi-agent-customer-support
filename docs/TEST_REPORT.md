# Test Report

Generated 04 December 2026, 13:52 by `scripts/generate_test_report.py` (re-run it to refresh; nothing here is hand-edited).

## 1. Summary

| Result | Test functions | Executed cases (incl. parametrised) |
|---|---|---|
| **ALL PASSING** | 279 | 357 |

- Executed cases: passed **352** | failed **0** | skipped **5** (a parametrised test counts once per case) | run time 24.0s (sum of test times)
- Statement coverage of `backend/`: **92.7%** (1704 of 1839 statements)
- Skipped tests are real-tokeniser checks that need `transformers`, which is deliberately not in the main requirements; they are run separately (see Section 6).

## 2. Test environment

| Item | Value |
|---|---|
| Platform | Windows 11 |
| Python | 3.12.3 |
| pytest / pytest-cov | 8.3.4 / 6.0.0 |
| FastAPI / SQLAlchemy / LangGraph | 0.115.6 / 2.0.36 / 0.2.62 |
| Database / cache | PostgreSQL 16, Redis 7 (docker compose), schema migrated and seeded |
| LLM provider | `mock`: deterministic, so results do not depend on a live model or spend API quota |
| Embeddings / translation | `lsa` offline embeddings / `dictionary` offline translation (same as CI) |

## 3. Results by level and module

| Level | Module | Test functions | Passed | Failed | Skipped |
|---|---|---|---|---|---|
| Unit | `unit/test_colab_helpers.py` | 11 | 6 | 0 | 5 |
| Unit | `unit/test_dataset_v2.py` | 33 | 33 | 0 | 0 |
| Unit | `unit/test_escalation_api.py` | 13 | 13 | 0 | 0 |
| Unit | `unit/test_escalation_fix.py` | 23 | 23 | 0 | 0 |
| Unit | `unit/test_evaluation_metrics.py` | 8 | 8 | 0 | 0 |
| Unit | `unit/test_finetuning_scaffold.py` | 4 | 4 | 0 | 0 |
| Unit | `unit/test_health_checks.py` | 4 | 4 | 0 | 0 |
| Unit | `unit/test_input_guardrails.py` | 13 | 13 | 0 | 0 |
| Unit | `unit/test_intent_model.py` | 12 | 12 | 0 | 0 |
| Unit | `unit/test_language_detection.py` | 4 | 4 | 0 | 0 |
| Unit | `unit/test_live_translation.py` | 7 | 7 | 0 | 0 |
| Unit | `unit/test_metrics.py` | 6 | 6 | 0 | 0 |
| Unit | `unit/test_order_verification.py` | 18 | 18 | 0 | 0 |
| Unit | `unit/test_rate_limit.py` | 10 | 10 | 0 | 0 |
| Unit | `unit/test_response_localization.py` | 8 | 8 | 0 | 0 |
| Unit | `unit/test_retrieval.py` | 5 | 5 | 0 | 0 |
| Unit | `unit/test_retrieval_eval.py` | 9 | 9 | 0 | 0 |
| Unit | `unit/test_security.py` | 7 | 7 | 0 | 0 |
| Unit | `unit/test_sentiment_and_guardrails.py` | 11 | 11 | 0 | 0 |
| Unit | `unit/test_translation.py` | 8 | 8 | 0 | 0 |
| Integration | `integration/test_agent_graph.py` | 7 | 7 | 0 | 0 |
| Integration | `integration/test_llm_fallback.py` | 24 | 24 | 0 | 0 |
| Integration | `integration/test_order_verification_flow.py` | 9 | 9 | 0 | 0 |
| API / system | `api/test_admin_api.py` | 8 | 8 | 0 | 0 |
| API / system | `api/test_chat_api.py` | 7 | 7 | 0 | 0 |
| API / system | `api/test_order_verification_api.py` | 6 | 6 | 0 | 0 |
| API / system | `api/test_request_id.py` | 4 | 4 | 0 | 0 |

## 4. Requirement traceability matrix

Each test is mapped to the requirements it genuinely verifies (rules in `scripts/generate_test_report.py`). A requirement with no automated test is shown as such, with the other evidence that exists.

| ID | Requirement | Tests | Passing | Status / other evidence |
|---|---|---|---|---|
| FR-1 | Accept customer support queries in natural language | 7 | 7 | Covered. |
| FR-2 | Support multilingual query processing | 29 | 29 | Covered. |
| FR-3 | Detect the language of the customer query | 6 | 6 | Covered. |
| FR-4 | Translate customer queries and responses when required | 25 | 25 | Covered. |
| FR-5 | Perform sentiment analysis on customer queries | 7 | 7 | Covered. |
| FR-6 | Identify customer intent for routing and processing | 13 | 13 | Covered. |
| FR-7 | Orchestrator agent routes tasks to specialised agents | 7 | 7 | Covered. |
| FR-8 | Retrieval Agent uses hybrid retrieval (BM25 + vector search) | 15 | 15 | Covered. |
| FR-9 | Action Agent executes external actions (order tracking, refund checking) | 36 | 36 | Covered. |
| FR-10 | Response Agent generates responses using the (fine-tuned) LLM | 40 | 35 | **Partially covered.** Prompt/format code and the mock provider are tested; the fine-tuned model is not deployed or tested as the live LLM. |
| FR-11 | Compute confidence scores for generated responses | 3 | 3 | Covered. |
| FR-12 | Escalate unresolved or low-confidence queries to human support | 46 | 46 | Covered. |
| FR-13 | Maintain conversation history and logs | 14 | 14 | Covered. |
| FR-14 | Support automatic knowledge base updates and re-indexing | 4 | 4 | Covered. |
| FR-15 | Support comparative evaluation and testing mechanisms | 17 | 17 | Covered. |
| NFR-1 | Scalability for increasing customer requests | 6 | 6 | **Partially covered.** Only the cross-replica rate limit is tested; there is no multi-instance load test. Not load-tested beyond a single instance; Redis-backed rate limiter lets limits hold across replicas. |
| NFR-2 | Reliable and stable responses | 2 | 2 | **Partially covered.** Input-validation rejection only; no soak or stability test. |
| NFR-3 | High availability during operation | 29 | 29 | Covered. |
| NFR-4 | Modular and maintainable architecture | 1 | 1 | **Partially covered.** One test (parallel fan-in); modularity is otherwise architectural. |
| NFR-5 | Independent modification of agents | 0 | 0 | **No automated test.** Architectural: each agent is a separate LangGraph node behind a typed state object. |
| NFR-6 | Secure storage of logs and customer history | 14 | 14 | Covered. |
| NFR-7 | Interface easy to use and understand | 0 | 0 | **No automated test.** Manual: demonstration UI (frontend/index.html) and agent console; no usability study. |
| NFR-8 | Future extension with additional agents or modules | 0 | 0 | **No automated test.** Architectural: provider interfaces for LLM, embeddings and translation. |
| NFR-9 | Tolerate failures without complete shutdown | 39 | 39 | Covered. |
| NFR-10 | Maintain audit logs for all activities | 17 | 17 | Covered. |
| NFR-11 | Deployment across different environments | 0 | 0 | **No automated test.** scripts/smoke_test.py (25 behavioural checks against the running docker compose stack: demo scenarios, access control, Prometheus, Grafana) passed on 29 Nov; run manually, not by pytest. |
| NFR-12 | Monitoring and observability mechanisms | 39 | 39 | Covered. |
| PR-1 | Average response time below 3 seconds | 0 | 0 | **No automated test.** scripts/measure_latency.py on the deployed stack, 30 Nov: English mean 1.90 s, Hindi 3.66 s at the default setting (Hindi fails); 0.98 s and 2.90 s with low reasoning effort. |
| PR-2 | Retrieval latency within acceptable limits | 0 | 0 | **No automated test.** Per-component latency in the evaluation harness. |
| PR-3 | High response accuracy | 20 | 20 | **Partially covered.** Tests cover the code that MEASURES accuracy and the intent classifier; response accuracy itself is measured by the evaluation harness. |
| PR-4 | High retrieval relevance | 17 | 17 | **Partially covered.** Tests cover the relevance metric code; retrieval relevance itself is measured by the evaluation harness. |
| PR-5 | Concurrent request processing | 0 | 0 | **No automated test.** scripts/load_test.py: 50 concurrent requests, 10 workers (single machine). |
| PR-6 | Fine-tuned model reduces computational cost vs large baselines | 0 | 0 | **No automated test.** Not measured: needs the fine-tuned model deployed and costed against a baseline. |
| PR-7 | Stable performance under increased load | 0 | 0 | **No automated test.** scripts/load_test.py burst test; no sustained multi-host test exists. |
| PR-8 | Monitoring metrics update in near real time | 6 | 6 | Covered. |
| SAFE | Safety (SRS 2.2.4.2): never deliver a response flagged unsafe; do not fabricate order data | 77 | 77 | Covered. |
| SEC | Security (SRS 2.2.4.3): no hardcoded secrets, validated input, access control on admin surface | 69 | 69 | Covered. |
| O1 | Objective 1: annotated customer-support dataset | 33 | 33 | Covered. |
| O2 | Objective 2: fine-tune Llama 3 8B with LoRA and deploy as primary LLM | 48 | 43 | **Partially covered.** Dataset/format/masking helpers are tested; no training run or model generation is executed under test. |
| O3 | Objective 3: multi-agent architecture (orchestrator + 3 specialists) | 7 | 7 | Covered. Verified through the integration tests listed above; see FR-7. |
| O4 | Objective 4: hybrid RAG with automated re-indexing | 9 | 9 | Covered. |
| O5 | Objective 5: rigorous comparative evaluation | 17 | 17 | Covered. |

**Requirements with no automated test:** NFR-5, NFR-7, NFR-8, NFR-11, PR-1, PR-2, PR-5, PR-6, PR-7. These rest on the other evidence shown, which is weaker than a repeatable automated check; the report should say so rather than imply full coverage.

## 5. Test cases

| TC | Level | Module | Test | What it verifies | Requirements | Result |
|---|---|---|---|---|---|---|
| TC-001 | API / system | `test_admin_api.py` | `TestAdminAuth.test_admin_api_accepts_correct_key` | Admin api accepts correct key | NFR-6, SEC | PASS |
| TC-002 | API / system | `test_admin_api.py` | `TestAdminAuth.test_admin_api_refuses_all_requests_when_unconfigured` | Admin api refuses all requests when unconfigured | NFR-6, SEC | PASS |
| TC-003 | API / system | `test_admin_api.py` | `TestAdminAuth.test_admin_api_rejects_missing_key_when_configured` | Admin api rejects missing key when configured | NFR-6, SEC | PASS |
| TC-004 | API / system | `test_admin_api.py` | `TestAdminAuth.test_admin_api_rejects_wrong_key_when_configured` | Admin api rejects wrong key when configured | NFR-6, SEC | PASS |
| TC-005 | API / system | `test_admin_api.py` | `TestKnowledgeDocumentCrud.test_create_publishes_a_kb_update_event` | Verifies the write path actually reaches Redis (backend/services/kb_events.py), | FR-14, O4 | PASS |
| TC-006 | API / system | `test_admin_api.py` | `TestKnowledgeDocumentCrud.test_create_update_and_deactivate_round_trip` | Create update and deactivate round trip | FR-14, O4 | PASS |
| TC-007 | API / system | `test_admin_api.py` | `TestKnowledgeDocumentCrud.test_reindex_consumer_picks_up_a_new_document` | End-to-end: a document created via the admin API becomes searchable through the | FR-14, O4 | PASS |
| TC-008 | API / system | `test_admin_api.py` | `TestKnowledgeDocumentCrud.test_updating_a_missing_document_returns_404` | Updating a missing document returns 404 | FR-14, O4 | PASS |
| TC-009 | API / system | `test_chat_api.py` | `TestChatEndpoint.test_empty_message_is_rejected_with_422` | Empty message is rejected with 422 | FR-1, NFR-2, SEC | PASS |
| TC-010 | API / system | `test_chat_api.py` | `TestChatEndpoint.test_general_query_is_escalated` | General query is escalated | FR-1, FR-11, FR-12 | PASS |
| TC-011 | API / system | `test_chat_api.py` | `TestChatEndpoint.test_hindi_query_is_detected_translated_and_localized` | Hindi query is detected translated and localized | FR-1, FR-2, FR-3, FR-4, FR-5 | PASS |
| TC-012 | API / system | `test_chat_api.py` | `TestChatEndpoint.test_missing_message_field_is_rejected_with_422` | Missing message field is rejected with 422 | FR-1, NFR-2, SEC | PASS |
| TC-013 | API / system | `test_chat_api.py` | `TestChatEndpoint.test_order_query_returns_grounded_response` | Order query returns grounded response | FR-1, FR-9, FR-10 | PASS |
| TC-014 | API / system | `test_chat_api.py` | `TestChatEndpoint.test_reusing_a_session_id_continues_the_same_conversation` | Reusing a session id continues the same conversation | FR-1, FR-13 | PASS |
| TC-015 | API / system | `test_chat_api.py` | `TestHealthEndpoint.test_health_returns_ok_after_startup` | Health returns ok after startup | FR-1, NFR-3, NFR-12 | PASS |
| TC-016 | API / system | `test_order_verification_api.py` | `TestChatEndpointVerification.test_customer_email_field_unlocks_the_order` | Customer email field unlocks the order | FR-9, SAFE, SEC | PASS |
| TC-017 | API / system | `test_order_verification_api.py` | `TestChatEndpointVerification.test_default_behaviour_is_the_open_demo` | Default behaviour is the open demo | FR-9, SAFE, SEC | PASS |
| TC-018 | API / system | `test_order_verification_api.py` | `TestChatEndpointVerification.test_overlong_email_field_is_rejected` | Overlong email field is rejected | FR-9, SAFE, SEC | PASS |
| TC-019 | API / system | `test_order_verification_api.py` | `TestChatEndpointVerification.test_two_turns_in_one_session` | Two turns in one session | FR-9, SAFE, SEC | PASS |
| TC-020 | API / system | `test_order_verification_api.py` | `TestChatEndpointVerification.test_without_an_email_the_response_carries_no_order_data` | Without an email the response carries no order data | FR-9, SAFE, SEC | PASS |
| TC-021 | API / system | `test_order_verification_api.py` | `TestChatEndpointVerification.test_wrong_customer_email_field_is_refused` | Wrong customer email field is refused | FR-9, SAFE, SEC | PASS |
| TC-022 | API / system | `test_request_id.py` | `TestRequestIDMiddleware.test_an_incoming_request_id_is_honored_not_overwritten` | An incoming request id is honored not overwritten | NFR-10, NFR-12 | PASS |
| TC-023 | API / system | `test_request_id.py` | `TestRequestIDMiddleware.test_health_endpoint_also_gets_a_request_id` | Health endpoint also gets a request id | NFR-10, NFR-12 | PASS |
| TC-024 | API / system | `test_request_id.py` | `TestRequestIDMiddleware.test_response_includes_a_generated_request_id_when_none_was_sent` | Response includes a generated request id when none was sent | NFR-10, NFR-12 | PASS |
| TC-025 | API / system | `test_request_id.py` | `TestRequestIDMiddleware.test_two_requests_get_two_different_generated_ids` | Two requests get two different generated ids | NFR-10, NFR-12 | PASS |
| TC-026 | Integration | `test_agent_graph.py` | `TestAgentGraph.test_full_hindi_demo_scenario_end_to_end` | The project PPT's flagship demo scenario: a Hindi query about a delayed order's | FR-2, FR-3, FR-4, FR-5, FR-7, O3 | PASS |
| TC-027 | Integration | `test_agent_graph.py` | `TestAgentGraph.test_high_confidence_grounded_query_is_not_escalated` | High confidence grounded query is not escalated | FR-7, FR-11, FR-12, O3 | PASS |
| TC-028 | Integration | `test_agent_graph.py` | `TestAgentGraph.test_low_confidence_general_query_is_escalated` | Low confidence general query is escalated | FR-7, FR-11, FR-12, O3 | PASS |
| TC-029 | Integration | `test_agent_graph.py` | `TestAgentGraph.test_nonexistent_order_is_reported_not_fabricated` | Nonexistent order is reported not fabricated | FR-7, FR-9, SAFE, O3 | PASS |
| TC-030 | Integration | `test_agent_graph.py` | `TestAgentGraph.test_order_specific_query_grounds_response_in_real_order_data` | Regression test for the bug where MockProvider ignored the action agent's | FR-7, FR-9, SAFE, O3 | PASS |
| TC-031 | Integration | `test_agent_graph.py` | `TestAgentGraph.test_response_matches_customer_intent_not_retrieved_context_keywords` | Regression test for the bug where template selection scanned the entire prompt | FR-6, FR-7, O3 | PASS |
| TC-032 | Integration | `test_agent_graph.py` | `TestAgentGraph.test_retrieval_and_action_agents_both_ran_in_parallel_and_fanned_in` | Confirms the fan-out/fan-in graph topology actually works: both parallel | FR-7, FR-8, NFR-4, O3 | PASS |
| TC-033 | Integration | `test_llm_fallback.py` | `TestBuildResilientProvider.test_an_unusable_fallback_model_is_skipped_not_fatal` | An unusable fallback model is skipped not fatal | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-034 | Integration | `test_llm_fallback.py` | `TestBuildResilientProvider.test_configured_fallback_models_come_before_the_mock` | Configured fallback models come before the mock | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-035 | Integration | `test_llm_fallback.py` | `TestBuildResilientProvider.test_fallback_model_list_parsing` | Fallback model list parsing | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-036 | Integration | `test_llm_fallback.py` | `TestBuildResilientProvider.test_live_primary_is_wrapped_and_ends_in_the_mock` | Live primary is wrapped and ends in the mock | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-037 | Integration | `test_llm_fallback.py` | `TestBuildResilientProvider.test_mock_primary_needs_no_wrapper` | Mock primary needs no wrapper | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-038 | Integration | `test_llm_fallback.py` | `TestFallbackProvider.test_ends_at_the_mock_which_cannot_fail` | Ends at the mock which cannot fail | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-039 | Integration | `test_llm_fallback.py` | `TestFallbackProvider.test_falls_through_to_the_next_provider_and_marks_the_response` | Falls through to the next provider and marks the response | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-040 | Integration | `test_llm_fallback.py` | `TestFallbackProvider.test_name_is_the_primarys_so_metrics_stay_labelled_by_the_configured_provider` | Name is the primarys so metrics stay labelled by the configured provider | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-041 | Integration | `test_llm_fallback.py` | `TestFallbackProvider.test_primary_success_is_untouched` | Primary success is untouched | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-042 | Integration | `test_llm_fallback.py` | `TestFallbackProvider.test_raises_only_if_everything_failed` | Raises only if everything failed | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-043 | Integration | `test_llm_fallback.py` | `TestFallbackProvider.test_recovery_is_noticed` | Recovery is noticed | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-044 | Integration | `test_llm_fallback.py` | `TestFallbackProvider.test_skips_a_failing_fallback_and_uses_the_next` | Skips a failing fallback and uses the next | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-045 | Integration | `test_llm_fallback.py` | `TestGroqReasoningEffort.test_a_non_reasoning_model_never_receives_the_parameter` | A non reasoning model never receives the parameter | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-046 | Integration | `test_llm_fallback.py` | `TestGroqReasoningEffort.test_configured_effort_is_sent_to_a_reasoning_model` | Configured effort is sent to a reasoning model | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-047 | Integration | `test_llm_fallback.py` | `TestGroqReasoningEffort.test_default_sends_no_reasoning_parameter` | Default sends no reasoning parameter | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-048 | Integration | `test_llm_fallback.py` | `TestHealthAndMetrics.test_chat_returns_200_not_500_when_the_llm_is_down` | Chat returns 200 not 500 when the llm is down | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-049 | Integration | `test_llm_fallback.py` | `TestHealthAndMetrics.test_fallbacks_are_counted` | Fallbacks are counted | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-050 | Integration | `test_llm_fallback.py` | `TestHealthAndMetrics.test_health_recovers_when_the_llm_comes_back` | Health recovers when the llm comes back | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-051 | Integration | `test_llm_fallback.py` | `TestHealthAndMetrics.test_health_shows_the_llm_as_unknown_before_any_call_then_degraded_after_a_failure` | Health shows the llm as unknown before any call then degraded after a failure | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-052 | Integration | `test_llm_fallback.py` | `TestPipelineWhenTheLiveLlmFails.test_a_mock_answer_is_escalated_to_a_human_not_passed_off_as_normal` | A mock answer is escalated to a human not passed off as normal | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-053 | Integration | `test_llm_fallback.py` | `TestPipelineWhenTheLiveLlmFails.test_a_working_fallback_model_is_not_escalated` | A working fallback model is not escalated | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-054 | Integration | `test_llm_fallback.py` | `TestPipelineWhenTheLiveLlmFails.test_normal_operation_is_unaffected` | Normal operation is unaffected | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-055 | Integration | `test_llm_fallback.py` | `TestPipelineWhenTheLiveLlmFails.test_the_customer_still_gets_an_answer_grounded_in_real_order_data` | The customer still gets an answer grounded in real order data | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-056 | Integration | `test_llm_fallback.py` | `TestPipelineWhenTheLiveLlmFails.test_without_the_wrapper_the_failure_propagates_which_is_the_bug_this_fixes` | Without the wrapper the failure propagates which is the bug this fixes | FR-10, FR-12, NFR-3, NFR-9, NFR-12 | PASS |
| TC-057 | Integration | `test_order_verification_flow.py` | `TestVerificationEndToEnd.test_a_real_order_with_the_wrong_email_and_a_missing_order_get_the_same_reply` | The enumeration check, through the whole pipeline: an attacker sweeping order IDs must not | FR-9, SAFE, SEC | PASS |
| TC-058 | Integration | `test_order_verification_flow.py` | `TestVerificationEndToEnd.test_correct_email_in_the_message_discloses_the_order` | Correct email in the message discloses the order | FR-9, SAFE, SEC | PASS |
| TC-059 | Integration | `test_order_verification_flow.py` | `TestVerificationEndToEnd.test_correct_email_in_the_request_field_discloses_the_order` | Correct email in the request field discloses the order | FR-9, SAFE, SEC | PASS |
| TC-060 | Integration | `test_order_verification_flow.py` | `TestVerificationEndToEnd.test_no_email_nothing_is_disclosed` | No email nothing is disclosed | FR-9, SAFE, SEC | PASS |
| TC-061 | Integration | `test_order_verification_flow.py` | `TestVerificationEndToEnd.test_questions_that_involve_no_order_are_unaffected` | Questions that involve no order are unaffected | FR-9, SAFE, SEC | PASS |
| TC-062 | Integration | `test_order_verification_flow.py` | `TestVerificationEndToEnd.test_the_owner_email_never_appears_in_the_graph_result` | The owner email never appears in the graph result | FR-9, SAFE, SEC | PASS |
| TC-063 | Integration | `test_order_verification_flow.py` | `TestVerificationEndToEnd.test_the_two_turn_flow_recovers_the_order_id_from_history` | The two turn flow recovers the order id from history | FR-9, SAFE, SEC | PASS |
| TC-064 | Integration | `test_order_verification_flow.py` | `TestVerificationEndToEnd.test_wrong_email_nothing_is_disclosed` | Wrong email nothing is disclosed | FR-9, SAFE, SEC | PASS |
| TC-065 | Integration | `test_order_verification_flow.py` | `TestVerificationOffKeepsTheDemoWorking.test_the_open_demo_contract_is_unchanged` | The open demo contract is unchanged | FR-9, SAFE, SEC | PASS |
| TC-066 | Unit | `test_colab_helpers.py` | `TestBuildExample.test_build_dataset_rows_counts_what_it_dropped` | Build dataset rows counts what it dropped | FR-10, O2 | PASS |
| TC-067 | Unit | `test_colab_helpers.py` | `TestBuildExample.test_loss_covers_only_the_assistant_reply_and_its_end_token` | Loss covers only the assistant reply and its end token | FR-10, O2 | PASS |
| TC-068 | Unit | `test_colab_helpers.py` | `TestBuildExample.test_too_long_rows_are_dropped_not_truncated` | Too long rows are dropped not truncated | FR-10, O2 | PASS |
| TC-069 | Unit | `test_colab_helpers.py` | `TestEvaluation.test_empty_generation_is_an_error_not_a_crash` | Empty generation is an error not a crash | FR-10, O2 | PASS |
| TC-070 | Unit | `test_colab_helpers.py` | `TestEvaluation.test_good_reply_scores_valid_and_a_hallucinated_number_does_not` | Good reply scores valid and a hallucinated number does not | FR-10, O2 | PASS |
| TC-071 | Unit | `test_colab_helpers.py` | `TestEvaluation.test_token_f1` | Token f1 | FR-10, O2 | PASS |
| TC-072 | Unit | `test_colab_helpers.py` | `TestRealLlama3Tokenizer.test_every_pilot_dataset_row_matches_the_template` | Every pilot dataset row matches the template | FR-10, O2 | SKIP (could not import 'transformers': No module named 'transformers') |
| TC-073 | Unit | `test_colab_helpers.py` | `TestRealLlama3Tokenizer.test_hindi_answer_round_trips` | Hindi answer round trips | FR-10, O2 | SKIP (could not import 'transformers': No module named 'transformers') |
| TC-074 | Unit | `test_colab_helpers.py` | `TestRealLlama3Tokenizer.test_prompt_ends_at_the_assistant_header_so_inference_matches` | Prompt ends at the assistant header so inference matches | FR-10, O2 | SKIP (could not import 'transformers': No module named 'transformers') |
| TC-075 | Unit | `test_colab_helpers.py` | `TestRealLlama3Tokenizer.test_split_reproduces_the_official_chat_template_exactly` | If my prompt + answer concatenation differed from how the template renders the full | FR-10, O2 | SKIP (could not import 'transformers': No module named 'transformers') |
| TC-076 | Unit | `test_colab_helpers.py` | `TestRealLlama3Tokenizer.test_trained_span_decodes_to_exactly_the_answer_plus_end_token` | Trained span decodes to exactly the answer plus end token | FR-10, O2 | SKIP (could not import 'transformers': No module named 'transformers') |
| TC-077 | Unit | `test_dataset_v2.py` | `test_end_to_end_with_the_offline_teacher` | Runs plan -> queries -> answers -> build against FakeTeacher and checks the files | O1, O2 | PASS |
| TC-078 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_a_message_naming_a_different_order_than_planned_is_rejected` | A message naming a different order than planned is rejected | O1, O2 | PASS |
| TC-079 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_first_30_pool_orders_are_exactly_the_seeded_database_orders` | First 30 pool orders are exactly the seeded database orders | O1, O2 | PASS |
| TC-080 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_hindi_message_must_actually_be_devanagari` | Hindi message must actually be devanagari | O1, O2 | PASS |
| TC-081 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_json_array_parsing_tolerates_code_fences_and_chatter` | Json array parsing tolerates code fences and chatter | O1, O2 | PASS |
| TC-082 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_missing_key_fails_loudly_instead_of_silently_using_the_mock` | Missing key fails loudly instead of silently using the mock | O1, O2 | PASS |
| TC-083 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_order_id_is_appended_when_the_teacher_forgot_it` | Order id is appended when the teacher forgot it | O1, O2 | PASS |
| TC-084 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_orders_are_status_compatible_with_the_intent` | Orders are status compatible with the intent | O1, O2 | PASS |
| TC-085 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_plan_is_deterministic_and_respects_the_scenario_rules` | Plan is deterministic and respects the scenario rules | O1, O2 | PASS |
| TC-086 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_scenario_must_match_what_the_pipeline_actually_did` (8 cases) | Scenario must match what the pipeline actually did | O1, O2 | PASS |
| TC-087 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_typographic_variants_are_normalised` | Typographic variants are normalised | O1, O2 | PASS |
| TC-088 | Unit | `test_dataset_v2.py` | `TestGeneratorHelpers.test_unexpected_order_id_is_rejected` | Unexpected order id is rejected | O1, O2 | PASS |
| TC-089 | Unit | `test_dataset_v2.py` | `TestNearDuplicatesAndSplits.test_exact_and_near_duplicates_are_dropped_distinct_ones_kept` | Exact and near duplicates are dropped distinct ones kept | O1, O2 | PASS |
| TC-090 | Unit | `test_dataset_v2.py` | `TestNearDuplicatesAndSplits.test_held_out_rows_too_similar_to_training_are_dropped` | Held out rows too similar to training are dropped | O1, O2 | PASS |
| TC-091 | Unit | `test_dataset_v2.py` | `TestNearDuplicatesAndSplits.test_review_sample_prioritises_warned_and_hindi_and_covers_intents` | Review sample prioritises warned and hindi and covers intents | O1, O2 | PASS |
| TC-092 | Unit | `test_dataset_v2.py` | `TestNearDuplicatesAndSplits.test_split_is_deterministic_stratified_and_partitions_everything` | Split is deterministic stratified and partitions everything | O1, O2 | PASS |
| TC-093 | Unit | `test_dataset_v2.py` | `TestOrderStatusContradiction.test_a_wrong_status_claim_is_detected` (5 cases) | A wrong status claim is detected | O1, O2 | PASS |
| TC-094 | Unit | `test_dataset_v2.py` | `TestOrderStatusContradiction.test_correct_or_conditional_statements_are_not_flagged` (9 cases) | Correct or conditional statements are not flagged | O1, O2 | PASS |
| TC-095 | Unit | `test_dataset_v2.py` | `TestOrderStatusContradiction.test_it_surfaces_as_a_review_warning_not_a_rejection` | It surfaces as a review warning not a rejection | O1, O2 | PASS |
| TC-096 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_a_good_entry_passes_with_no_warnings` | A good entry passes with no warnings | O1, O2 | PASS |
| TC-097 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_devanagari_digits_are_normalised_before_grounding` | Devanagari digits are normalised before grounding | O1, O2 | PASS |
| TC-098 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_english_expected_but_hindi_given` | English expected but hindi given | O1, O2 | PASS |
| TC-099 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_hindi_expected_but_english_given` | Hindi expected but english given | O1, O2 | PASS |
| TC-100 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_ignoring_the_order_details_is_a_warning` | Ignoring the order details is a warning | O1, O2 | PASS |
| TC-101 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_invented_number_is_an_error` | Invented number is an error | O1, O2 | PASS |
| TC-102 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_markdown_is_rejected` | Markdown is rejected | O1, O2 | PASS |
| TC-103 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_missing_order_id_prompt_is_only_a_warning` | Missing order id prompt is only a warning | O1, O2 | PASS |
| TC-104 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_negative_sentiment_without_empathy_is_a_warning` | Negative sentiment without empathy is a warning | O1, O2 | PASS |
| TC-105 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_numbers_present_in_the_prompt_are_allowed_even_if_reformatted` | Numbers present in the prompt are allowed even if reformatted | O1, O2 | PASS |
| TC-106 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_order_not_found_must_be_acknowledged` | Order not found must be acknowledged | O1, O2 | PASS |
| TC-107 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_outage_must_not_claim_the_order_is_missing` | Outage must not claim the order is missing | O1, O2 | PASS |
| TC-108 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_system_prompt_leak_is_rejected` | System prompt leak is rejected | O1, O2 | PASS |
| TC-109 | Unit | `test_dataset_v2.py` | `TestValidateEntry.test_too_short_and_too_long` | Too short and too long | O1, O2 | PASS |
| TC-110 | Unit | `test_escalation_api.py` | `TestAuth.test_401_without_or_with_a_wrong_key` | 401 without or with a wrong key | FR-12, FR-13, NFR-6, NFR-10, SEC | PASS |
| TC-111 | Unit | `test_escalation_api.py` | `TestAuth.test_503_when_no_api_key_is_configured` | 503 when no api key is configured | FR-12, FR-13, NFR-6, NFR-10, SEC | PASS |
| TC-112 | Unit | `test_escalation_api.py` | `TestAuth.test_every_route_is_protected` | Every route is protected | FR-12, FR-13, NFR-6, NFR-10, SEC | PASS |
| TC-113 | Unit | `test_escalation_api.py` | `TestDetailAndResolution.test_bad_status_value_is_rejected` | Bad status value is rejected | FR-12, FR-13, NFR-10 | PASS |
| TC-114 | Unit | `test_escalation_api.py` | `TestDetailAndResolution.test_detail_includes_the_whole_conversation_in_order` | Detail includes the whole conversation in order | FR-12, FR-13, NFR-10 | PASS |
| TC-115 | Unit | `test_escalation_api.py` | `TestDetailAndResolution.test_resolve_then_reopen` | Resolve then reopen | FR-12, FR-13, NFR-10 | PASS |
| TC-116 | Unit | `test_escalation_api.py` | `TestDetailAndResolution.test_unknown_ticket_is_404_for_read_and_update` | Unknown ticket is 404 for read and update | FR-12, FR-13, NFR-10 | PASS |
| TC-117 | Unit | `test_escalation_api.py` | `TestQueue.test_empty_queue` | Empty queue | FR-12, FR-13, NFR-10 | PASS |
| TC-118 | Unit | `test_escalation_api.py` | `TestQueue.test_invalid_parameters_are_rejected` | Invalid parameters are rejected | FR-12, FR-13, NFR-10 | PASS |
| TC-119 | Unit | `test_escalation_api.py` | `TestQueue.test_non_escalated_turns_create_no_ticket` | Non escalated turns create no ticket | FR-12, FR-13, NFR-10 | PASS |
| TC-120 | Unit | `test_escalation_api.py` | `TestQueue.test_open_is_oldest_first_and_resolved_listing_is_newest_first` | Open is oldest first and resolved listing is newest first | FR-12, FR-13, NFR-10 | PASS |
| TC-121 | Unit | `test_escalation_api.py` | `TestQueue.test_status_filter_and_limit` | Status filter and limit | FR-12, FR-13, NFR-10 | PASS |
| TC-122 | Unit | `test_escalation_api.py` | `TestQueue.test_ticket_shows_the_question_that_caused_it_and_the_reply` | Ticket shows the question that caused it and the reply | FR-12, FR-13, NFR-10 | PASS |
| TC-123 | Unit | `test_escalation_fix.py` | `TestDemoPagesAreServed.test_root_and_console_serve_the_html` | Root and console serve the html | SAFE | PASS |
| TC-124 | Unit | `test_escalation_fix.py` | `TestFactCheckInTheGuardrailsNode.test_off_by_default_the_reply_passes_through` | Off by default the reply passes through | SAFE | PASS |
| TC-125 | Unit | `test_escalation_fix.py` | `TestFactCheckInTheGuardrailsNode.test_on_a_grounded_reply_is_untouched` | On a grounded reply is untouched | SAFE | PASS |
| TC-126 | Unit | `test_escalation_fix.py` | `TestFactCheckInTheGuardrailsNode.test_on_an_invented_fact_is_replaced_and_escalated` | On an invented fact is replaced and escalated | SAFE | PASS |
| TC-127 | Unit | `test_escalation_fix.py` | `TestHumanHandoff.test_can_be_switched_off` | Can be switched off | SAFE | PASS |
| TC-128 | Unit | `test_escalation_fix.py` | `TestHumanHandoff.test_explicit_requests_for_a_person_escalate` (8 cases) | Explicit requests for a person escalate | SAFE | PASS |
| TC-129 | Unit | `test_escalation_fix.py` | `TestHumanHandoff.test_ordinary_messages_do_not_escalate` (7 cases) | Ordinary messages do not escalate | SAFE | PASS |
| TC-130 | Unit | `test_escalation_fix.py` | `TestHumanHandoff.test_translated_text_is_checked_too` | Translated text is checked too | SAFE | PASS |
| TC-131 | Unit | `test_escalation_fix.py` | `TestReplyFactCheck.test_conditionals_and_history_are_not_flagged` | Conditionals and history are not flagged | SAFE | PASS |
| TC-132 | Unit | `test_escalation_fix.py` | `TestReplyFactCheck.test_grounded_replies_pass` (5 cases) | Grounded replies pass | SAFE | PASS |
| TC-133 | Unit | `test_escalation_fix.py` | `TestReplyFactCheck.test_hindi_digits_are_normalised` | Hindi digits are normalised | SAFE | PASS |
| TC-134 | Unit | `test_escalation_fix.py` | `TestReplyFactCheck.test_invented_facts_are_caught` (4 cases) | Invented facts are caught | SAFE | PASS |
| TC-135 | Unit | `test_escalation_fix.py` | `TestReplyFactCheck.test_status_check_needs_an_order_record` | Status check needs an order record | SAFE | PASS |
| TC-136 | Unit | `test_escalation_fix.py` | `TestRetrievalNodeSimilarity.test_a_greeting_is_never_measured` | A greeting is never measured | SAFE | PASS |
| TC-137 | Unit | `test_escalation_fix.py` | `TestRetrievalNodeSimilarity.test_off_by_default_nothing_is_computed` | Off by default nothing is computed | SAFE | PASS |
| TC-138 | Unit | `test_escalation_fix.py` | `TestRetrievalNodeSimilarity.test_off_topic_general_message_is_measured_but_gets_no_documents` | Off topic general message is measured but gets no documents | SAFE | PASS |
| TC-139 | Unit | `test_escalation_fix.py` | `TestRetrievalNodeSimilarity.test_ordinary_intents_are_measured` | Ordinary intents are measured | SAFE | PASS |
| TC-140 | Unit | `test_escalation_fix.py` | `TestSimilarityEscalation.test_a_reply_backed_by_an_order_record_is_not_escalated` | A reply backed by an order record is not escalated | SAFE | PASS |
| TC-141 | Unit | `test_escalation_fix.py` | `TestSimilarityEscalation.test_an_llm_outage_keeps_its_own_reason` | An llm outage keeps its own reason | SAFE | PASS |
| TC-142 | Unit | `test_escalation_fix.py` | `TestSimilarityEscalation.test_default_is_off_and_changes_nothing` | Default is off and changes nothing | SAFE | PASS |
| TC-143 | Unit | `test_escalation_fix.py` | `TestSimilarityEscalation.test_high_similarity_does_not_escalate` | High similarity does not escalate | SAFE | PASS |
| TC-144 | Unit | `test_escalation_fix.py` | `TestSimilarityEscalation.test_low_similarity_escalates_when_on` | Low similarity escalates when on | SAFE | PASS |
| TC-145 | Unit | `test_escalation_fix.py` | `TestSimilarityEscalation.test_not_computed_means_no_escalation` | Not computed means no escalation | SAFE | PASS |
| TC-146 | Unit | `test_evaluation_metrics.py` | `TestAggregate.test_aggregate_computes_correct_means` | Aggregate computes correct means | FR-15, PR-3, PR-4, O5 | PASS |
| TC-147 | Unit | `test_evaluation_metrics.py` | `TestScoreQuery.test_correct_intent_is_marked_correct` | Correct intent is marked correct | FR-15, PR-3, PR-4, O5 | PASS |
| TC-148 | Unit | `test_evaluation_metrics.py` | `TestScoreQuery.test_empty_expected_keywords_scores_full_coverage` | Empty expected keywords scores full coverage | FR-15, PR-3, PR-4, O5 | PASS |
| TC-149 | Unit | `test_evaluation_metrics.py` | `TestScoreQuery.test_incorrect_intent_is_marked_incorrect` | Incorrect intent is marked incorrect | FR-15, PR-3, PR-4, O5 | PASS |
| TC-150 | Unit | `test_evaluation_metrics.py` | `TestScoreQuery.test_keyword_coverage_reflects_partial_match` | Keyword coverage reflects partial match | FR-15, PR-3, PR-4, O5 | PASS |
| TC-151 | Unit | `test_evaluation_metrics.py` | `TestScoreQuery.test_no_expected_category_means_relevance_not_scored` | No expected category means relevance not scored | FR-15, PR-3, PR-4, O5 | PASS |
| TC-152 | Unit | `test_evaluation_metrics.py` | `TestScoreQuery.test_retrieval_not_relevant_when_top_category_differs` | Retrieval not relevant when top category differs | FR-15, PR-3, PR-4, O5 | PASS |
| TC-153 | Unit | `test_evaluation_metrics.py` | `TestScoreQuery.test_retrieval_relevant_when_top_category_matches_expected` | Retrieval relevant when top category matches expected | FR-15, PR-3, PR-4, O5 | PASS |
| TC-154 | Unit | `test_finetuning_scaffold.py` | `TestFormatInstruction.test_formats_entry_into_chat_message_structure` | Formats entry into chat message structure | FR-10, O2 | PASS |
| TC-155 | Unit | `test_finetuning_scaffold.py` | `TestFormatInstruction.test_intent_and_sentiment_labels_are_folded_into_system_prompt` | Intent and sentiment labels are folded into system prompt | FR-10, O2 | PASS |
| TC-156 | Unit | `test_finetuning_scaffold.py` | `TestLoRAConfig.test_default_config_targets_attention_projections` | Default config targets attention projections | FR-10, O2 | PASS |
| TC-157 | Unit | `test_finetuning_scaffold.py` | `TestLoRAConfig.test_training_config_specifies_llama3_base_model` | Training config specifies llama3 base model | FR-10, O2 | PASS |
| TC-158 | Unit | `test_health_checks.py` | `TestCheckDatabase.test_returns_false_when_connection_fails` | Returns false when connection fails | NFR-3, NFR-9, NFR-12 | PASS |
| TC-159 | Unit | `test_health_checks.py` | `TestCheckDatabase.test_returns_true_when_query_succeeds` | Returns true when query succeeds | NFR-3, NFR-9, NFR-12 | PASS |
| TC-160 | Unit | `test_health_checks.py` | `TestCheckRedis.test_returns_false_when_ping_fails` | Returns false when ping fails | NFR-3, NFR-9, NFR-12 | PASS |
| TC-161 | Unit | `test_health_checks.py` | `TestCheckRedis.test_returns_true_when_ping_succeeds` | Returns true when ping succeeds | NFR-3, NFR-9, NFR-12 | PASS |
| TC-162 | Unit | `test_input_guardrails.py` | `TestChatEndpoint.test_blocked_message_returns_200_with_the_flag_set` | Blocked message returns 200 with the flag set | SAFE, SEC | PASS |
| TC-163 | Unit | `test_input_guardrails.py` | `TestChatEndpoint.test_normal_message_is_not_flagged` | Normal message is not flagged | SAFE, SEC | PASS |
| TC-164 | Unit | `test_input_guardrails.py` | `TestCheckInput.test_a_support_message_starting_with_the_word_system_and_a_colon_is_flagged_as_role_spoofing` | A support message starting with the word system and a colon is flagged as role spoofing | SAFE, SEC | PASS |
| TC-165 | Unit | `test_input_guardrails.py` | `TestCheckInput.test_attacks_are_blocked_by_the_expected_rule` (17 cases) | Attacks are blocked by the expected rule | SAFE, SEC | PASS |
| TC-166 | Unit | `test_input_guardrails.py` | `TestCheckInput.test_every_dataset_v2_style_pilot_message_would_pass` | Every dataset v2 style pilot message would pass | SAFE, SEC | PASS |
| TC-167 | Unit | `test_input_guardrails.py` | `TestCheckInput.test_every_evaluation_query_passes` | Every evaluation query passes | SAFE, SEC | PASS |
| TC-168 | Unit | `test_input_guardrails.py` | `TestCheckInput.test_legitimate_messages_pass` (13 cases) | Legitimate messages pass | SAFE, SEC | PASS |
| TC-169 | Unit | `test_input_guardrails.py` | `TestGraphIntegration.test_blocked_message_never_reaches_the_llm_or_retrieval` | Blocked message never reaches the llm or retrieval | SAFE, SEC | PASS |
| TC-170 | Unit | `test_input_guardrails.py` | `TestGraphIntegration.test_blocked_result_has_every_field_the_api_layer_reads` | Blocked result has every field the api layer reads | SAFE, SEC | PASS |
| TC-171 | Unit | `test_input_guardrails.py` | `TestGraphIntegration.test_normal_message_still_flows_through_the_whole_pipeline` | Normal message still flows through the whole pipeline | SAFE, SEC | PASS |
| TC-172 | Unit | `test_input_guardrails.py` | `TestOutputLeakCheckIsActuallyActive.test_a_single_quoted_sentence_of_the_system_prompt_is_a_leak` | A single quoted sentence of the system prompt is a leak | SAFE | PASS |
| TC-173 | Unit | `test_input_guardrails.py` | `TestOutputLeakCheckIsActuallyActive.test_ordinary_replies_are_not_flagged` (3 cases) | Ordinary replies are not flagged | SAFE | PASS |
| TC-174 | Unit | `test_input_guardrails.py` | `TestOutputLeakCheckIsActuallyActive.test_whitespace_differences_do_not_hide_a_leak` | Whitespace differences do not hide a leak | SAFE | PASS |
| TC-175 | Unit | `test_intent_model.py` | `TestModelLoading.test_corrupt_file_returns_none_not_an_exception` | Corrupt file returns none not an exception | FR-6, PR-3 | PASS |
| TC-176 | Unit | `test_intent_model.py` | `TestModelLoading.test_missing_file_returns_none` | Missing file returns none | FR-6, PR-3 | PASS |
| TC-177 | Unit | `test_intent_model.py` | `TestShippedModel.test_hybrid_keeps_every_hand_written_query_the_rules_got_right` | The rules score 100% on the 20 hand-written queries; swapping in the hybrid must not | FR-6, PR-3 | PASS |
| TC-178 | Unit | `test_intent_model.py` | `TestShippedModel.test_model_covers_all_seven_intents` | Model covers all seven intents | FR-6, PR-3 | PASS |
| TC-179 | Unit | `test_intent_model.py` | `TestStrategies.test_hybrid_trusts_a_specific_rule_over_the_model` | Hybrid trusts a specific rule over the model | FR-6, PR-3 | PASS |
| TC-180 | Unit | `test_intent_model.py` | `TestStrategies.test_hybrid_uses_the_model_only_where_the_rules_found_nothing` | Hybrid uses the model only where the rules found nothing | FR-6, PR-3 | PASS |
| TC-181 | Unit | `test_intent_model.py` | `TestStrategies.test_keyword_strategy_never_consults_the_model` | Keyword strategy never consults the model | FR-6, PR-3 | PASS |
| TC-182 | Unit | `test_intent_model.py` | `TestStrategies.test_learned_uses_the_model_when_confident_else_the_rules` | Learned uses the model when confident else the rules | FR-6, PR-3 | PASS |
| TC-183 | Unit | `test_intent_model.py` | `TestStrategies.test_no_model_degrades_to_the_rules_instead_of_failing` (2 cases) | No model degrades to the rules instead of failing | FR-6, PR-3 | PASS |
| TC-184 | Unit | `test_intent_model.py` | `TestStrategies.test_rules_behave_as_before` | Rules behave as before | FR-6, PR-3 | PASS |
| TC-185 | Unit | `test_intent_model.py` | `TestTrainAndEvaluate.test_report_structure_and_a_model_that_learns` | Report structure and a model that learns | FR-6, PR-3 | PASS |
| TC-186 | Unit | `test_intent_model.py` | `TestTrainAndEvaluate.test_threshold_is_chosen_from_the_grid_on_validation` | Threshold is chosen from the grid on validation | FR-6, PR-3 | PASS |
| TC-187 | Unit | `test_language_detection.py` | `TestLanguageDetection.test_devanagari_hindi_is_detected_reliably` | Devanagari hindi is detected reliably | FR-2, FR-3 | PASS |
| TC-188 | Unit | `test_language_detection.py` | `TestLanguageDetection.test_plain_english_is_detected_reliably` | Plain english is detected reliably | FR-2, FR-3 | PASS |
| TC-189 | Unit | `test_language_detection.py` | `TestLanguageDetection.test_romanized_hindi_is_unreliable_and_falls_back_to_english` | Documents a real, verified limitation (see docs/LIMITATIONS.md): langdetect | FR-2, FR-3 | PASS |
| TC-190 | Unit | `test_language_detection.py` | `TestLanguageDetection.test_short_ascii_text_confidently_misdetected_as_other_language_is_corrected` | Regression test for a real bug found during Day 6 QA: 'cancel my order' detects | FR-2, FR-3 | PASS |
| TC-191 | Unit | `test_live_translation.py` | `TestGetTranslationProvider.test_deep_translator_default_resolves_to_mymemory` | Deep translator default resolves to mymemory | FR-2, FR-4 | PASS |
| TC-192 | Unit | `test_live_translation.py` | `TestGetTranslationProvider.test_explicit_google_translate_resolves_to_google_provider` | Explicit google translate resolves to google provider | FR-2, FR-4 | PASS |
| TC-193 | Unit | `test_live_translation.py` | `TestLiveTranslationRouting.test_google_provider_follows_the_same_routing` | Google provider follows the same routing | FR-2, FR-4 | PASS |
| TC-194 | Unit | `test_live_translation.py` | `TestLiveTranslationRouting.test_incoming_hindi_query_falls_back_to_dictionary_on_live_failure` | Incoming hindi query falls back to dictionary on live failure | FR-2, FR-4, NFR-9 | PASS |
| TC-195 | Unit | `test_live_translation.py` | `TestLiveTranslationRouting.test_incoming_hindi_query_uses_the_live_backend_when_it_succeeds` | Incoming hindi query uses the live backend when it succeeds | FR-2, FR-4 | PASS |
| TC-196 | Unit | `test_live_translation.py` | `TestLiveTranslationRouting.test_outgoing_response_localization_never_calls_the_live_backend` | The asymmetric design's whole point: en->hi must stay on the fast, zero-latency- | FR-2, FR-4 | PASS |
| TC-197 | Unit | `test_live_translation.py` | `TestLiveTranslationRouting.test_same_language_is_a_passthrough_without_calling_the_live_backend` | Same language is a passthrough without calling the live backend | FR-2, FR-4 | PASS |
| TC-198 | Unit | `test_metrics.py` | `TestRecordChatRequest.test_action_error_increments_action_agent_errors` | Action error increments action agent errors | NFR-12, PR-8 | PASS |
| TC-199 | Unit | `test_metrics.py` | `TestRecordChatRequest.test_escalated_request_increments_escalations_counter` | Escalated request increments escalations counter | NFR-12, PR-8 | PASS |
| TC-200 | Unit | `test_metrics.py` | `TestRecordChatRequest.test_guardrails_failure_reason_increments_guardrails_counter` | Guardrails failure reason increments guardrails counter | NFR-12, PR-8 | PASS |
| TC-201 | Unit | `test_metrics.py` | `TestRecordChatRequest.test_missing_optional_fields_does_not_raise` | Missing optional fields does not raise | NFR-12, PR-8 | PASS |
| TC-202 | Unit | `test_metrics.py` | `TestRecordChatRequest.test_non_escalated_request_does_not_increment_escalations` | Non escalated request does not increment escalations | NFR-12, PR-8 | PASS |
| TC-203 | Unit | `test_metrics.py` | `TestRecordChatRequest.test_records_a_request_with_correct_labels` | Records a request with correct labels | NFR-12, PR-8 | PASS |
| TC-204 | Unit | `test_order_verification.py` | `TestActionAgentWithVerificationOff.test_behaves_exactly_as_before_and_never_verifies` | Behaves exactly as before and never verifies | FR-9, SAFE, SEC | PASS |
| TC-205 | Unit | `test_order_verification.py` | `TestActionAgentWithVerificationOn.test_asks_for_verification_before_looking_anything_up` | Asks for verification before looking anything up | FR-9, SAFE, SEC | PASS |
| TC-206 | Unit | `test_order_verification.py` | `TestActionAgentWithVerificationOn.test_correct_email_in_the_request_field_discloses_the_order` | Correct email in the request field discloses the order | FR-9, SAFE, SEC | PASS |
| TC-207 | Unit | `test_order_verification.py` | `TestActionAgentWithVerificationOn.test_correct_email_written_in_the_message_works_and_is_case_insensitive` | Correct email written in the message works and is case insensitive | FR-9, SAFE, SEC | PASS |
| TC-208 | Unit | `test_order_verification.py` | `TestActionAgentWithVerificationOn.test_database_outage_is_reported_as_an_outage_not_a_failed_verification` | Database outage is reported as an outage not a failed verification | FR-9, SAFE, SEC | PASS |
| TC-209 | Unit | `test_order_verification.py` | `TestActionAgentWithVerificationOn.test_missing_order_id_is_still_asked_for_first` | Missing order id is still asked for first | FR-9, SAFE, SEC | PASS |
| TC-210 | Unit | `test_order_verification.py` | `TestActionAgentWithVerificationOn.test_nonexistent_order_and_wrong_email_are_indistinguishable` | If these differed, the bot would reveal which order IDs exist. | FR-9, SAFE, SEC | PASS |
| TC-211 | Unit | `test_order_verification.py` | `TestActionAgentWithVerificationOn.test_wrong_email_is_refused_and_the_order_is_never_loaded` | Wrong email is refused and the order is never loaded | FR-9, SAFE, SEC | PASS |
| TC-212 | Unit | `test_order_verification.py` | `TestHelpers.test_extract_email` (5 cases) | Extract email | FR-9, SAFE, SEC | PASS |
| TC-213 | Unit | `test_order_verification.py` | `TestHelpers.test_last_order_id_comes_from_the_customer_not_the_agent` | Last order id comes from the customer not the agent | FR-9, SAFE, SEC | PASS |
| TC-214 | Unit | `test_order_verification.py` | `TestHelpers.test_most_recent_customer_order_id_wins` | Most recent customer order id wins | FR-9, SAFE, SEC | PASS |
| TC-215 | Unit | `test_order_verification.py` | `TestHelpers.test_no_history` | No history | FR-9, SAFE, SEC | PASS |
| TC-216 | Unit | `test_order_verification.py` | `TestOrchestratorRecoversTheOrderIdFromEarlierTurns.test_no_email_in_the_message_means_no_recovery` | No email in the message means no recovery | FR-9, SAFE, SEC | PASS |
| TC-217 | Unit | `test_order_verification.py` | `TestOrchestratorRecoversTheOrderIdFromEarlierTurns.test_off_the_flow_is_unchanged` | Off the flow is unchanged | FR-9, SAFE, SEC | PASS |
| TC-218 | Unit | `test_order_verification.py` | `TestOrchestratorRecoversTheOrderIdFromEarlierTurns.test_on_and_email_present_the_id_is_recovered_and_the_action_agent_runs` | On and email present the id is recovered and the action agent runs | FR-9, SAFE, SEC | PASS |
| TC-219 | Unit | `test_order_verification.py` | `TestPromptsAndReplies.test_mock_reply_discloses_no_order_detail` (2 cases) | Mock reply discloses no order detail | FR-9, SAFE, SEC | PASS |
| TC-220 | Unit | `test_order_verification.py` | `TestPromptsAndReplies.test_verification_failed_prompt_does_not_confirm_the_order_exists` | Verification failed prompt does not confirm the order exists | FR-9, SAFE, SEC | PASS |
| TC-221 | Unit | `test_order_verification.py` | `TestPromptsAndReplies.test_verification_required_prompt_forbids_revealing_anything` | Verification required prompt forbids revealing anything | FR-9, SAFE, SEC | PASS |
| TC-222 | Unit | `test_rate_limit.py` | `TestRedisSlidingWindowRateLimiter.test_allows_up_to_the_limit_then_rejects` | Allows up to the limit then rejects | NFR-1, NFR-9, SEC | PASS |
| TC-223 | Unit | `test_rate_limit.py` | `TestRedisSlidingWindowRateLimiter.test_backend_setting_selects_the_limiter` | Backend setting selects the limiter | NFR-1, NFR-9, SEC | PASS |
| TC-224 | Unit | `test_rate_limit.py` | `TestRedisSlidingWindowRateLimiter.test_keys_are_independent` | Keys are independent | NFR-1, NFR-9, SEC | PASS |
| TC-225 | Unit | `test_rate_limit.py` | `TestRedisSlidingWindowRateLimiter.test_old_hits_fall_out_of_the_window` | Old hits fall out of the window | NFR-1, NFR-9, SEC | PASS |
| TC-226 | Unit | `test_rate_limit.py` | `TestRedisSlidingWindowRateLimiter.test_redis_outage_falls_back_to_the_in_memory_limiter` | Redis outage falls back to the in memory limiter | NFR-1, NFR-9, SEC | PASS |
| TC-227 | Unit | `test_rate_limit.py` | `TestRedisSlidingWindowRateLimiter.test_two_replicas_share_one_budget` | The reason this backend exists: with per-process counters each of two replicas would | NFR-1, NFR-9, SEC | PASS |
| TC-228 | Unit | `test_rate_limit.py` | `TestSlidingWindowRateLimiter.test_allows_requests_up_to_the_limit` | Allows requests up to the limit | NFR-9, SEC | PASS |
| TC-229 | Unit | `test_rate_limit.py` | `TestSlidingWindowRateLimiter.test_keys_are_independent` | Keys are independent | NFR-9, SEC | PASS |
| TC-230 | Unit | `test_rate_limit.py` | `TestSlidingWindowRateLimiter.test_old_hits_fall_out_of_the_window` | Old hits fall out of the window | NFR-9, SEC | PASS |
| TC-231 | Unit | `test_rate_limit.py` | `TestSlidingWindowRateLimiter.test_rejects_requests_beyond_the_limit` | Rejects requests beyond the limit | NFR-9, SEC | PASS |
| TC-232 | Unit | `test_response_localization.py` | `TestIsPredominantlyDevanagari.test_empty_text_is_not_devanagari` | Empty text is not devanagari | FR-2, FR-4 | PASS |
| TC-233 | Unit | `test_response_localization.py` | `TestIsPredominantlyDevanagari.test_mostly_english_with_one_hindi_word_is_not_devanagari` | Mostly english with one hindi word is not devanagari | FR-2, FR-4 | PASS |
| TC-234 | Unit | `test_response_localization.py` | `TestIsPredominantlyDevanagari.test_mostly_hindi_with_a_couple_english_words_is_devanagari` | Mostly hindi with a couple english words is devanagari | FR-2, FR-4 | PASS |
| TC-235 | Unit | `test_response_localization.py` | `TestIsPredominantlyDevanagari.test_pure_english_text_is_not_devanagari` | Pure english text is not devanagari | FR-2, FR-4 | PASS |
| TC-236 | Unit | `test_response_localization.py` | `TestIsPredominantlyDevanagari.test_pure_hindi_text_is_devanagari` | Pure hindi text is devanagari | FR-2, FR-4 | PASS |
| TC-237 | Unit | `test_response_localization.py` | `TestResponseLocalizationNode.test_english_customer_is_unaffected` | English customer is unaffected | FR-2, FR-4 | PASS |
| TC-238 | Unit | `test_response_localization.py` | `TestResponseLocalizationNode.test_english_response_for_hindi_customer_still_gets_translated` | MockProvider (and any provider that can't follow a natural-language instruction) | FR-2, FR-4 | PASS |
| TC-239 | Unit | `test_response_localization.py` | `TestResponseLocalizationNode.test_response_already_in_hindi_is_passed_through_without_translation` | Response already in hindi is passed through without translation | FR-2, FR-4 | PASS |
| TC-240 | Unit | `test_retrieval.py` | `TestBM25Index.test_build_then_search_returns_relevant_doc` | Build then search returns relevant doc | FR-8, O4 | PASS |
| TC-241 | Unit | `test_retrieval.py` | `TestBM25Index.test_irrelevant_query_returns_no_high_noise_matches` | Irrelevant query returns no high noise matches | FR-8, O4 | PASS |
| TC-242 | Unit | `test_retrieval.py` | `TestBM25Index.test_search_before_build_raises` | Search before build raises | FR-8, O4 | PASS |
| TC-243 | Unit | `test_retrieval.py` | `TestTokenization.test_stemming_normalizes_morphological_variants` | Stemming normalizes morphological variants | FR-8, O4 | PASS |
| TC-244 | Unit | `test_retrieval.py` | `TestTokenization.test_tokenize_lowercases_and_strips_punctuation` | Tokenize lowercases and strips punctuation | FR-8, O4 | PASS |
| TC-245 | Unit | `test_retrieval_eval.py` | `TestHelpers.test_bootstrap_interval_contains_the_mean_and_is_deterministic` | Bootstrap interval contains the mean and is deterministic | FR-8, FR-15, PR-4, O5 | PASS |
| TC-246 | Unit | `test_retrieval_eval.py` | `TestHelpers.test_query_metrics` | Query metrics | FR-8, FR-15, PR-4, O5 | PASS |
| TC-247 | Unit | `test_retrieval_eval.py` | `TestHelpers.test_split_is_stratified_disjoint_and_complete` | Split is stratified disjoint and complete | FR-8, FR-15, PR-4, O5 | PASS |
| TC-248 | Unit | `test_retrieval_eval.py` | `TestHelpers.test_threshold_curve` | Threshold curve | FR-8, FR-15, PR-4, O5 | PASS |
| TC-249 | Unit | `test_retrieval_eval.py` | `TestLabels.test_every_generator_situation_that_needs_documents_has_a_label` | Every generator situation that needs documents has a label | FR-8, FR-15, PR-4, O5 | PASS |
| TC-250 | Unit | `test_retrieval_eval.py` | `TestLabels.test_every_hand_written_label_matches_an_evaluation_query` | Every hand written label matches an evaluation query | FR-8, FR-15, PR-4, O5 | PASS |
| TC-251 | Unit | `test_retrieval_eval.py` | `TestLabels.test_every_labelled_title_exists_in_the_knowledge_base` | Every labelled title exists in the knowledge base | FR-8, FR-15, PR-4, O5 | PASS |
| TC-252 | Unit | `test_retrieval_eval.py` | `TestMatchesProduction.test_rank_reproduces_hybrid_retriever_search_exactly` (4 cases) | Rank reproduces hybrid retriever search exactly | FR-8, FR-15, PR-4, O5 | PASS |
| TC-253 | Unit | `test_retrieval_eval.py` | `TestMatchesProduction.test_the_relative_score_floor_that_disables_escalation` | The finding, pinned: with alpha 0.5 the top combined score cannot drop below 0.5, even | FR-8, FR-15, PR-4, O5 | PASS |
| TC-254 | Unit | `test_security.py` | `TestOptionalApiKey.test_allows_any_request_when_unconfigured` | Allows any request when unconfigured | NFR-6, SEC | PASS |
| TC-255 | Unit | `test_security.py` | `TestOptionalApiKey.test_allows_correct_key_when_configured` | Allows correct key when configured | NFR-6, SEC | PASS |
| TC-256 | Unit | `test_security.py` | `TestOptionalApiKey.test_rejects_wrong_key_when_configured` | Rejects wrong key when configured | NFR-6, SEC | PASS |
| TC-257 | Unit | `test_security.py` | `TestRequireApiKey.test_allows_correct_key` | Allows correct key | NFR-6, SEC | PASS |
| TC-258 | Unit | `test_security.py` | `TestRequireApiKey.test_rejects_with_401_on_missing_key` | Rejects with 401 on missing key | NFR-6, SEC | PASS |
| TC-259 | Unit | `test_security.py` | `TestRequireApiKey.test_rejects_with_401_on_wrong_key` | Rejects with 401 on wrong key | NFR-6, SEC | PASS |
| TC-260 | Unit | `test_security.py` | `TestRequireApiKey.test_rejects_with_503_when_unconfigured` | Rejects with 503 when unconfigured | NFR-6, SEC | PASS |
| TC-261 | Unit | `test_sentiment_and_guardrails.py` | `TestGuardrails.test_blocked_phrase_is_flagged` | Blocked phrase is flagged | FR-12, SAFE | PASS |
| TC-262 | Unit | `test_sentiment_and_guardrails.py` | `TestGuardrails.test_card_number_shaped_content_is_flagged` | Card number shaped content is flagged | FR-12, SAFE | PASS |
| TC-263 | Unit | `test_sentiment_and_guardrails.py` | `TestGuardrails.test_empty_response_fails` | Empty response fails | FR-12, SAFE | PASS |
| TC-264 | Unit | `test_sentiment_and_guardrails.py` | `TestGuardrails.test_excessively_long_response_fails` | Excessively long response fails | FR-12, SAFE | PASS |
| TC-265 | Unit | `test_sentiment_and_guardrails.py` | `TestGuardrails.test_normal_response_passes` | Normal response passes | FR-12, SAFE | PASS |
| TC-266 | Unit | `test_sentiment_and_guardrails.py` | `TestGuardrails.test_system_prompt_leak_is_flagged` | System prompt leak is flagged | FR-12, SAFE | PASS |
| TC-267 | Unit | `test_sentiment_and_guardrails.py` | `TestSentiment.test_genuinely_positive_support_feedback_is_still_positive` | The override targets specific negative-complaint phrases, not every sentence | FR-5 | PASS |
| TC-268 | Unit | `test_sentiment_and_guardrails.py` | `TestSentiment.test_negative_message_is_labeled_negative` | Negative message is labeled negative | FR-5 | PASS |
| TC-269 | Unit | `test_sentiment_and_guardrails.py` | `TestSentiment.test_neutral_message_is_labeled_neutral` | Neutral message is labeled neutral | FR-5 | PASS |
| TC-270 | Unit | `test_sentiment_and_guardrails.py` | `TestSentiment.test_not_satisfied_with_support_is_labeled_negative` | Regression test: VADER alone scores this +0.09 (positive) because "support" is | FR-5 | PASS |
| TC-271 | Unit | `test_sentiment_and_guardrails.py` | `TestSentiment.test_positive_message_is_labeled_positive` | Positive message is labeled positive | FR-5 | PASS |
| TC-272 | Unit | `test_translation.py` | `TestEnglishToHindi.test_known_vocabulary_is_translated` | Known vocabulary is translated | FR-2, FR-4 | PASS |
| TC-273 | Unit | `test_translation.py` | `TestEnglishToHindi.test_live_llm_style_response_has_majority_coverage` | Regression test: the dictionary was originally tuned for MockProvider's fixed | FR-2, FR-4 | PASS |
| TC-274 | Unit | `test_translation.py` | `TestHindiToEnglish.test_exact_demo_phrase_translates_fluently` | Exact demo phrase translates fluently | FR-2, FR-4 | PASS |
| TC-275 | Unit | `test_translation.py` | `TestHindiToEnglish.test_novel_word_combination_falls_back_to_word_substitution` | Novel word combination falls back to word substitution | FR-2, FR-4 | PASS |
| TC-276 | Unit | `test_translation.py` | `TestHindiToEnglish.test_order_id_is_extracted_and_reattached_without_breaking_phrase_match` | Order id is extracted and reattached without breaking phrase match | FR-2, FR-4 | PASS |
| TC-277 | Unit | `test_translation.py` | `TestHindiToEnglish.test_unknown_word_is_left_untranslated_and_flagged_as_partial` | Unknown word is left untranslated and flagged as partial | FR-2, FR-4 | PASS |
| TC-278 | Unit | `test_translation.py` | `TestPassthroughAndUnsupported.test_same_source_and_target_language_is_a_passthrough` | Same source and target language is a passthrough | FR-2, FR-4 | PASS |
| TC-279 | Unit | `test_translation.py` | `TestPassthroughAndUnsupported.test_unsupported_language_pair_returns_original_text` | Unsupported language pair returns original text | FR-2, FR-4 | PASS |

## 6. Not covered by this run (honest gaps)

- **GPU code is untested:** the Colab notebooks' model loading, training and generation cells have never been executed under test. Their tokenising, masking and scoring helpers are tested on a CPU.
- **Real-tokeniser tests** (`test_colab_helpers.py::TestRealLlama3Tokenizer`) are skipped here and run in a separate environment with `transformers` installed.
- **Redis rate-limiter Lua** is tested against `fakeredis` executing the real script, not a live Redis server.
- **Escalation API** tests run on in-memory SQLite, not Postgres.
- **Browser behaviour:** `frontend/index.html` and `frontend/agent_console.html` have no automated UI tests.
- **Performance requirements** (PR-1, PR-2, PR-5, PR-7) are measured by the load-test script and the evaluation harness, not by pytest, and must be re-measured with a live LLM for the final report.
- **LLM answer quality** is not tested here; it is measured by the evaluation harness and the dataset v2 evaluation.

## 7. How to reproduce

```
docker compose -f docker/docker-compose.yml up -d postgres redis
python -m alembic upgrade head && python scripts/seed_db.py
python scripts/generate_test_report.py
```
