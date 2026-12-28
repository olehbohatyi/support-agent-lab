# Chat API (v1)

Base URL of the local server: `http://localhost:8000/api/v1`. The short tour is in the [README](../README.md#demo).

With `DJANGO_DEBUG=true` the server also shows the full reference: Swagger UI at <http://localhost:8000/api/docs/>
(press "Authorize" and paste a tenant token) and the OpenAPI 3.1 schema at `/api/schema/`. To get the schema as a file:

```bash
uv run python manage.py spectacular --file openapi.yaml
```

Every request carries the tenant's token: `Authorization: Bearer <token>`. Only a sha256 of the
token is stored. Issue (or rotate) one with:

```bash
uv run python manage.py seed_demo
TOKEN=$(uv run python manage.py issue_token stadtwerke-musterstadt)
uv run python manage.py runserver
```

The seeded agent uses the fake provider (an echo, no API key needed). Set the tenant's
`AgentConfig.provider` to `anthropic` in the admin and `ANTHROPIC_API_KEY` in `.env` for a real model.

## Start a conversation

The channel says who the customer is, not the model. `customer_number` is optional; without it,
tools that need a customer ask for it.

```bash
curl -s -X POST localhost:8000/api/v1/conversations \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"customer_number": "SM-1001"}'
# 201 {"id": 1, "status": "open", "customer_number": "SM-1001", "handoff_reason": null, ...}
```

## Send a customer message

```bash
curl -s -X POST localhost:8000/api/v1/conversations/1/messages \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -H "X-Request-ID: msg-0001" \
  -d '{"content": "Kann ich meinen Abschlag senken?"}'
# 201 {"conversation_id": 1, "reply": "...", "stop_reason": "final_answer",
#      "status": "open", "run_id": 1, "replayed": false,
#      "kb_articles": [{"title": "Abschlag ändern", "source_path": "abschlag.de.md"}, ...]}
```

- `stop_reason`: `final_answer`, `handoff`, `awaiting_confirmation`, `max_steps`, `budget_exceeded`, `error`.
  `budget_exceeded` covers tokens and time (a run stops after 150 seconds, plus at most one model call).
  When the agent gives up (the last three), the reply is a fixed fallback and the conversation is handed off.
- `kb_articles` are the knowledge-base articles the model was given for this message, best match first (up to 3,
  may be empty). They are search results, not citations: the model may have used one, several or none. A channel
  should show them as "related articles", and only next to a `final_answer`.
- `X-Request-ID` is optional. A retry with the same id returns the first reply with `200` and
  `"replayed": true`; the agent and its write tools do not run again. The id is echoed in the response header.
  Reusing an id for a different message is a `409`. `status` is the conversation's current status, also on a replay.
- One message per conversation is processed at a time; a second one sent meanwhile gets `409 conversation_busy`.
- Messages are rate-limited per tenant (`AGENT_MESSAGE_RATE`, default `30/min`).
- **Write tools need the customer's confirmation.** When the agent wants to change data (meter reading,
  billing address), nothing is written yet: `stop_reason` is `awaiting_confirmation`, `status` is
  `awaiting_confirmation`, and `reply` is a fixed question built from the change. Only an explicit yes as the
  next message (`"Ja"`, `"Ja bitte"`, `"yes"`, `"ich bestätige"`) runs it; any other message cancels it.
  A pending change expires after 30 minutes.
- **Some messages go straight to a person**, without the model: asking for a human, legal matters, abuse
  (German and English keywords; a tenant can add its own in `handoff_rules.keywords`). The response has
  `stop_reason: "handoff"` and the conversation's `handoff_reason` says why.

## Read a conversation with its trace

```bash
curl -s localhost:8000/api/v1/conversations/1 -H "Authorization: Bearer $TOKEN"
# 200 {"id": 1, "status": "open", "messages": [...],
#      "runs": [{"stop_reason": "final_answer", "total_tokens": 42, "cost_usd": null,
#                "kb_articles": [], "confirmation": null, "summary": null,
#                "steps": [{"index": 0, "kind": "llm_call", "latency_ms": 3, "payload": {...}}]}]}
```

`confirmation` says what happened to a change that was waiting when the message came in: made, failed, cancelled or
expired. It is the note the model gets. The change itself runs in code before the first step, so it is not in `steps`.
`summary` is `null` while the whole dialogue fits into the model's context. In a longer one it is the text the model got
in place of the oldest messages, how many it replaces, and the tokens and cost of writing it (0 tokens when an earlier
summary was reused). They are not part of the run's `total_tokens` and `cost_usd`.

## When a person has the conversation

```bash
curl -s localhost:8000/api/v1/conversations/waiting -H "Authorization: Bearer $TOKEN"
# 200 {"conversations": [{"id": 1, "customer_number": "SM-1001", "handoff_reason": "legal",
#      "handoff_summary": "...", "waiting_since": "2026-12-28T21:40:00Z"}]}
curl -s -X POST localhost:8000/api/v1/conversations/1/reply -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"content": "Guten Tag, ich kümmere mich darum."}'
# 201 {"conversation_id": 1, "status": "handed_off", "message": {"role": "human_agent", ...}, "replayed": false}
curl -s -X POST localhost:8000/api/v1/conversations/1/give-back -H "Authorization: Bearer $TOKEN"
# 200 {"id": 1, "status": "open", ...}
```

- After a hand-off the agent is silent. **A customer message is then stored for the operator and answered with `202`**
  and the stored message instead of the agent's reply.
- `waiting` lists the conversations that are with a person, the longest waiting customer first, at most 50.
  `waiting_since` is `null` when the operator wrote last.
- `reply` stores the operator's answer in the dialogue. Delivering it to the customer is the channel's job.
- `give-back` works only when the operator wrote last. Otherwise the customer's question would stay unanswered, because
  the agent reacts to new messages only. After it the agent sees the operator's replies, marked as a colleague's.
- `X-Request-ID` protects both kinds of messages from being stored twice.

## Draft a reply for the operator

```bash
curl -s -X POST localhost:8000/api/v1/conversations/1/suggest -H "Authorization: Bearer $TOKEN"
# 200 {"conversation_id": 1, "draft": "Guten Tag, ...", "kb_articles": [...],
#      "model": "claude-opus-5-6", "total_tokens": 2003, "cost_usd": "0.012345", "latency_ms": 4950}
```

After a hand-off a person answers. This writes a draft for them from the dialogue and the knowledge base. It works in
every status, runs no tools, stores nothing and sends nothing to the customer. Points the model could not know are left
as notes in `[square brackets]`, so a draft always needs a person to read it. A repeated call writes a new draft and
costs tokens again; drafts and messages share one rate limit.

## Statistics

```bash
curl -s "localhost:8000/api/v1/statistics?days=7" -H "Authorization: Bearer $TOKEN"
# 200 {"since": "2026-12-22", "conversations": 12, "handed_off": 3, "person_wait_seconds": 540.0, "runs": 31,
#      "stop_reasons": [{"reason": "final_answer", "runs": 22}, ...], "cost_usd": "0.412300",
#      "runs_without_price": 0, "latency_ms_median": 7200.0, "latency_ms_p95": 14100.0, "days": [...]}
```

- `days` is 1 to 90 calendar days, today included (default 30). The numbers cover this tenant only; eval runs have
  tenants of their own and are never included.
- **An unknown cost is not zero.** `cost_usd` is `null` when no run has a known price, and `runs_without_price` says how
  many runs the sum leaves out. Drafts for the operator are not stored, so their cost is not included.
- Times are medians. `latency_ms_*` skips runs without a model call. `person_wait_seconds` counts from the latest
  hand-off to the first reply of a person and skips customers who still wait.

## Errors

| Status | When |
|---|---|
| 400 | invalid body, or `customer_number` not found for this tenant |
| 401 | no token, malformed header, or unknown token |
| 404 | the conversation does not exist **or belongs to another tenant** |
| 409 | `conversation_busy` (another message is running), `request_in_progress` (same `X-Request-ID` still running), `request_id_reused` (same id, different message), `nothing_to_answer` (a draft before the first customer message), `not_handed_off` (the agent has the conversation), `customer_waiting` (give-back before the operator answered) |
| 429 | the tenant's rate limit for messages and drafts is reached |
| 502 | `draft_failed`: the model gave no complete draft |
| 503 | the tenant has no active agent configuration |
