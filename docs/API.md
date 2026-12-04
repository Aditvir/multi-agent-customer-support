# API Documentation

Base URL (local dev): `http://localhost:8000`

Interactive docs (FastAPI auto-generated, live once the server is running):
`http://localhost:8000/docs`

Also see `postman/agentic_support_system.postman_collection.json` for a runnable
collection with assertions - verified passing via Newman during development.

---

## `GET /api/health`

Liveness/readiness check.

**Response `200`:**
```json
{ "status": "ok", "agent_graph_ready": true }
```
`status` is `"starting"` and `agent_graph_ready` is `false` only in the brief window before
the app's lifespan startup (which builds the retriever and compiles the agent graph)
completes.

---

## `POST /api/chat`

Runs a customer message through the full multi-agent pipeline.

### Request

```json
{
  "message": "My package is delayed, can I get a refund? My order ID is ORD10007",
  "session_id": null
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `message` | string | yes | 1-2000 characters. Any language - see `docs/LIMITATIONS.md` #7 for detection scope (English/Hindi). |
| `session_id` | string \| null | no | Omit to start a new conversation. Pass a previously-returned `session_id` to continue one. |

### Response `200`

```json
{
  "response": "Based on our policy, refunds for eligible orders are processed within 5-7 business days... I checked order ORD10007 (Wireless Bluetooth Earbuds) - current status: delayed...",
  "response_localized": "Based on our policy, refunds for eligible orders हैं processed...",
  "detected_language": "en",
  "sentiment_label": "negative",
  "intent": "refund",
  "confidence_score": 0.92,
  "escalated": false,
  "escalation_reason": null,
  "retrieved_documents": [
    { "title": "Delay refund vs replacement choice", "category": "delay", "combined_score": 1.0 }
  ],
  "action_result": {
    "order_id": "ORD10007",
    "product_name": "Wireless Bluetooth Earbuds",
    "status": "delayed",
    "order_date": "2026-08-03T00:00:00",
    "expected_delivery_date": "2026-08-10T00:00:00",
    "refund_eligible": true,
    "refund_status": "none"
  },
  "llm_provider": "mock",
  "llm_model": "mock-template-v1",
  "llm_latency_ms": 0.07,
  "session_id": "d96c1e79-e329-4cb0-bbb0-7df1ca20e05c"
}
```

| Field | Notes |
|---|---|
| `response` | The English working response - what the agent pipeline actually reasoned in. |
| `response_localized` | Translated back to `detected_language`. Identical to `response` when the detected language is English. See `docs/LIMITATIONS.md` #6 for translation quality caveats. |
| `intent` | One of `refund`, `delay`, `cancellation`, `wrong_item`, `policy`, `order_status`, `general`. |
| `confidence_score` | 0-1. Combines retrieval relevance (60%) and the LLM's self-reported confidence (40%). |
| `escalated` | `true` if `confidence_score` fell below `ESCALATION_CONFIDENCE_THRESHOLD` (default 0.55), or if guardrails validation failed. |
| `action_result` | `null` if no order was referenced, the order wasn't found, or the lookup failed (see `escalation_reason`/response text for which). |
| `session_id` | Always returned - save it to continue the conversation on the next request. |

### Response `422` - validation error

```json
{ "detail": [{ "type": "string_too_short", "loc": ["body", "message"], "msg": "..." }] }
```
Standard FastAPI/Pydantic validation error shape. Triggers: empty `message`, missing
`message` field, `message` over 2000 characters.

### Response `500` - unhandled error

```json
{
  "error": "internal_error",
  "message": "Something went wrong processing your request. This has been logged - please try again, or contact support if the issue persists."
}
```
The full exception is logged server-side (structured JSON via structlog) with the request
path. See `docs/DECISIONS.md` for why this exists as a global handler rather than relying on
each endpoint to catch everything itself.

---

## Example: the project's flagship Hindi demo scenario

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है? मेरा ऑर्डर ORD10007 है"}'
```

Expect `detected_language: "hi"`, `intent: "refund"`, a populated `action_result` for
`ORD10007`, and `response_localized` differing from `response`. See `docs/DEMO.md` for the
full walkthrough and what to point out at each step.


## `GET /api/admin/escalations`  (admin, `X-API-Key` required)

The human-agent queue. Query: `status=open|resolved|all` (default `open`), `limit` 1-200 (default 50).
Open tickets come oldest first; other listings newest first. Each item: `id`, `status`, `reason`,
`created_at`, `resolved_at`, `conversation_id`, `session_id`, `customer_message` (the question that
triggered the ticket), `agent_response`, `detected_language`, `intent`, `sentiment_label`,
`confidence_score`. `503` if the server has no `API_KEY`; `401` for a wrong or missing key.

## `GET /api/admin/escalations/{id}`

The same fields plus `transcript`: every message in the conversation, oldest first
(`role`, `text`, `created_at`, `escalated`). `404` if the ticket does not exist.

## `PATCH /api/admin/escalations/{id}`

Body `{"status": "resolved"}` or `{"status": "open"}` (reopen). Sets or clears `resolved_at`.
Returns the updated ticket. Does not message the customer.

## `POST /api/chat` - new field `guardrail_blocked`

`true` when the input guardrails stopped the message before it reached the model (a prompt-injection
pattern). The response is then a fixed "please rephrase" reply with `llm_provider: "guardrail"`,
`intent: "blocked"`, `escalated: false`. Always present; `false` for every normal message.


## `POST /api/chat` - order verification (opt-in)

Request gains an optional `customer_email` (max 254 characters). It is only used when the server runs
with `ORDER_VERIFICATION=email`; otherwise it is ignored. When verification is on and an order is asked
about without a matching email, `action_result` is `null` and the reply asks for the email on the order.
The email may instead be written in the message text, and may arrive in a later turn of the same
`session_id`. A non-existent order and a wrong email give the same reply by design.
