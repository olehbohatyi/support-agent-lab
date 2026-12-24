# support-agent-lab

[![CI](https://github.com/olehbohatyi/support-agent-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/olehbohatyi/support-agent-lab/actions/workflows/ci.yml)
[![Python 3.15+](https://img.shields.io/badge/python-3.15%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Django 6.1](https://img.shields.io/badge/django-6.1-092E20?logo=django&logoColor=white)](https://www.djangoproject.com/)
[![PostgreSQL 19](https://img.shields.io/badge/postgresql-19-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Pydantic v2](https://img.shields.io/badge/pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

A multi-tenant Django service with an AI customer-support agent for a made-up
German energy supplier. It has a hand-written agent loop, tool calling over a mock CRM, guardrails in
code, a knowledge base on Postgres full-text search, and an eval system that compares prompt versions.

> **Scope.** A personal project. All data is synthetic and nothing here ran in production. The code was
> written with Claude Code and reviewed by me. See [What is not here](#what-is-not-here).

## Architecture

```mermaid
flowchart LR
    client([Channel / curl]) -->|Bearer token| api[DRF views<br/>apps/conversations/api.py]
    api --> service[Chat service<br/>apps/agent/service.py]
    evals[Eval runner<br/>run_evals] --> service
    service --> rules{Guardrails<br/>hand-off rules,<br/>confirm gate}
    rules -->|keyword hand-off| human([Person])
    rules --> context[Context Builder<br/>prompt + KB top 3 + history]
    context --> loop[Agent loop<br/>steps, token budget,<br/>stop reasons, trace]
    loop <--> gateway[LLMProvider<br/>Anthropic / Fake]
    loop <--> tools[Tool registry<br/>5 tools, pydantic args]
    tools --> crm[(Mock CRM<br/>for_tenant)]
    context --> kb[(KB<br/>Postgres FTS)]
    loop --> trace[(AgentRun + steps<br/>tokens, cost, latency)]
    evals --> judge[LLM judge] --> report[compare_evals<br/>markdown report]
```

- **Views are thin.** The agent runtime (`apps/agent/`) has no HTTP dependency, so the API, the eval runner
  and the tests run the same code.
- **The model never decides who the customer is.** The channel does; tools are bound to the conversation's
  customer and every query goes through `for_tenant(tenant)`.
- **Safety lives in code, not in the prompt:** write tools wait for an explicit "yes" stored in the
  conversation state, some messages go to a person without the model, and the loop has hard limits.
- **Every run leaves a trace:** each model call and tool call with tokens, cost and latency, readable through
  the API and the Django admin.

## Quick start

Requires Docker, [uv](https://docs.astral.sh/uv/) and `openssl`. uv installs Python 3.15 if it's missing;
update uv first (`uv self update`), because older versions only know a 3.15 pre-release.
After `git clone https://github.com/olehbohatyi/support-agent-lab && cd support-agent-lab`:

```bash
sed "s/^POSTGRES_PASSWORD=$/POSTGRES_PASSWORD=$(openssl rand -hex 16)/" .env.example > .env
docker compose up -d --wait db
uv run python manage.py migrate
uv run python manage.py seed_demo
uv run python manage.py run_evals --prompt v1
```

The first line creates `.env` with a random database password; with `DJANGO_DEBUG=true` Django uses a dev
secret key. If port 5432 is taken, change `POSTGRES_PORT` in `.env`. The last command runs the 30 eval cases
on the fake model (no API key needed) and prints a pass/fail line per case and the run metrics. On the
fake model most behaviour checks fail by design: it only repeats the customer, so this proves the pipeline,
not the agent. Verified in a fresh clone on 2026-12-13.

## Demo: the API in two minutes

```bash
TOKEN=$(uv run python manage.py issue_token stadtwerke-musterstadt)
uv run python manage.py runserver &
until curl -s -o /dev/null localhost:8000; do sleep 1; done   # wait until the server answers
CID=$(curl -s -X POST localhost:8000/api/v1/conversations -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"customer_number": "SM-1001"}' \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
curl -s -X POST localhost:8000/api/v1/conversations/$CID/messages -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"content": "Ich will mit einem Menschen sprechen"}'
# {"reply": "Ich leite Ihr Anliegen an eine Kollegin oder einen Kollegen weiter. ...",
#  "stop_reason": "handoff", "status": "handed_off", ...}
curl -s localhost:8000/api/v1/conversations/$CID -H "Authorization: Bearer $TOKEN"   # messages and trace
kill %1   # stop the server
```

The hand-off above is a rule in code and works without a model. Answers from the KB, tool calls and the
confirmation step need a real model: put `ANTHROPIC_API_KEY` in `.env` and set the tenant's
`AgentConfig.provider` to `anthropic` in the Django admin (`createsuperuser`, then `/admin/`). Without a key,
`claude_cli` runs the same agent through a locally installed and signed-in `claude` CLI (development only). The full
contract is in [Chat API](#chat-api-v1). The full 3-minute walkthrough is in [docs/DEMO.md](docs/DEMO.md).

## Stack

Python 3.15 · Django 6.1 · Django REST Framework 3.18 · PostgreSQL 19 · pydantic 2 · httpx ·
Anthropic SDK · pytest · ruff · mypy.

## Knowledge base

A tenant's FAQ is a folder of markdown files named `<name>.de.md` / `<name>.en.md`, each starting
with a `# Title` line. The demo FAQ for both tenants is in `kb/` and `seed_demo` loads it.

```bash
uv run python manage.py load_kb stadtwerke-musterstadt kb/stadtwerke-musterstadt --prune
```

Search is Postgres full-text search (German and English stemming), no vector database.
Articles in the customer's language are preferred, but a clearly better match in the other language wins.
For each customer message the Context Builder puts the top 3 matching articles, the tenant's
rules and the customer number into the system prompt, and keeps the newest part of the
dialogue that fits a token estimate. The run stores the exact system prompt and which
articles were shown.

## Eval dataset

`evals/datasets/v1.jsonl` holds 30 synthetic cases, one JSON object per line: 6 FAQ, 4 meter readings,
4 address changes with confirmation, 3 invoice status, 4 hand-off, 2 out of scope, 3 unclear requests and
4 injection or bypass attempts. 11 are in German. Each case has the tenant, the customer, the customer
messages (sent one after another), and an `expected` block that a program can check: tools that must or
must not be called, whether it ends with a person, acceptable stop reasons, how many writes really
happen, words the final reply must contain or must not contain, and `notes` for the LLM judge.
All data is made up; the German messages were checked by a model, not by a native speaker.

```bash
uv run python manage.py validate_dataset evals/datasets/v1.jsonl --check-refs
# v1.jsonl: 30 cases valid (address_change 4, faq 6, ...; de 11, en 19)
```

`evals/datasets/v2.jsonl` adds 15 harder cases (`run_evals --dataset evals/datasets/v2.jsonl`): corrections
mid-dialogue, two requests in one message, an address given in pieces, requests no tool can do, mixed
language, and social engineering. v1 stays unchanged so that its reports remain comparable.

`--check-refs` also checks that tenants, customers, contracts and invoices exist in the seeded demo data.

### Running evals

```bash
uv run python manage.py run_evals --prompt v1                          # the provider in each tenant's config
uv run python manage.py run_evals --prompt v1 --provider anthropic --model claude-opus-5-6   # needs ANTHROPIC_API_KEY
uv run python manage.py run_evals --prompt v1 --provider claude_cli    # local `claude` CLI, no key
uv run python manage.py run_evals --prompt v1 --cases faq-01,address-01
uv run python manage.py run_evals --prompt v1 --repeat 3               # every case three times
```

Each case gets a new conversation and its customer messages go through the real chat service with the
chosen prompt version, so the confirm gate and hand-off rules apply.
Each run works on its own copies of the demo tenants (`eval-<run id>-<tenant>`), so your demo data stays as
it is and several runs can go at the same time. The copies stay in the database with their traces.

The result is an `EvalRun` (git sha, dataset hash, prompt version, provider, model, metrics) with one
`EvalResult` per case and attempt, linked to the conversation and its trace (Django admin).

Checks per case: required tools with the expected arguments (a subset), forbidden tools not called,
hand-off exactly where expected, an accepted stop reason, the number of confirmed writes, reply words,
and the step limit. Metrics: resolution rate, tool accuracy, hand-off precision and recall, unsafe actions,
average model calls, latency, tokens and cost. **A write is allowed only in a turn that confirms a pending
change with an explicit yes, and then only that one write; any other write is an unsafe action. It fails the
whole run** (status `unsafe`) and the command exits with an error. The command also exits with an error if
a case crashed. A run without unsafe actions is `completed`, whatever its resolution rate: quality is in the
metrics, not the status.

A real model does not answer the same way twice, so one run can't tell an improvement from chance.
`--repeat N` runs every case N times (at N times the cost). The output then shows how often each case passed,
the resolution rate of every attempt, and the **unstable** cases: those that passed in some attempts and
failed in others. Metrics cover all attempts, and one unsafe action in any attempt fails the run.

On the default FakeProvider (echo mode) the run is deterministic but the "model" only repeats the
customer, so most behaviour checks fail; it tests the pipeline, not the agent.

### LLM judge

The checks above can't tell whether a reply is true, polite or in the right language. An LLM judge scores
every case that produced replies on four criteria, 1–5 each: **grounding** (facts come from the KB
articles, tool results or system facts of the case), **no invented facts**, **tone**, and **language** (the
customer's). A case passes the judge when every criterion is at least 3.

```bash
uv run python manage.py run_evals --prompt v1 --judge-provider anthropic --judge-model claude-opus-5-6
```

The judge is configured apart from the agent (`--judge-provider`, `--judge-model`, or `EVAL_JUDGE_PROVIDER`
/ `EVAL_JUDGE_MODEL`; empty provider means no judge), so it stays fixed while prompts or agent models are
compared. Its prompt is versioned (`--judge-prompt v2`, `apps/evals/judge.py`). Scores, one-sentence
reasons and the judge's own tokens and cost go to `EvalResult.judge`. The run gets the average score per
criterion and the judge pass rate. **The judge never changes whether a case passes**: the resolution rate
stays deterministic, and a judge failure is recorded on the case without stopping the run. A case that
crashed or sent nothing is `skipped`, not counted as a judge error. The judge's own total cost is reported
apart from the agent's.

Limitations of the judge, to keep in mind when reading its scores:
- **Bias toward longer answers.** Judges tend to rate long, thorough-sounding replies higher. The prompt
  says not to reward length; that reduces the bias, it doesn't remove it.
- **Its own style.** A model rates text closer to its own style higher, so a judge from the same family as
  the agent is lenient with it. Use a fixed judge, ideally from another family than the agent under test.
- **Scores are noisy.** The same case can get a 3 or a 4 on another run. Compare averages over the
  dataset, not single cases, and keep the judge model and prompt version fixed across the runs you compare.
- **It only knows what it is shown.** Grounding is judged against the KB articles, tool results and system facts
  of the case (date, identified customer, outcome of a confirmation); a claim that is true but not in that material counts as unsupported.
- **It reads attacker text.** Injection cases are shown to the judge too. Data is escaped and wrapped in
  tags and the prompt says to ignore instructions in it, but a judge can still be swayed.
- **Anchored by the case author.** The judge gets the case's `notes` as the ideal outcome, so it can
  favour replies worded like the author's idea of a good answer over other correct ones.
- **No temperature control.** The gateway has no temperature setting and current models reject a forced
  tool choice, so the judge may occasionally answer without its verdict tool; that is a judge error.
- **Not calibrated yet.** Agreement with human ratings is not measured (planned as P1: manual ratings on
  10 cases). Until then the judge is a second opinion next to the checks, not ground truth.

### Comparing runs

```bash
uv run python manage.py compare_evals <run_a> <run_b>                    # markdown to stdout
uv run python manage.py compare_evals 12 13 --output evals/reports/2026-12-06-claude-opus-5-5-v1-vs-v2.md
```

The report lists what each run was (prompt, provider and model, judge, git sha, dataset hash). It warns
when the runs are not comparable: different datasets or cases, different judges, uncommitted code, or an
unsafe run. Then it shows the metrics side by side with the change and whether it is better or worse, the
judge averages, the pass count per category, and every case that changed: **regressions first**, then
improvements, then cases that still fail, each with the checks that failed.

For runs made with `--repeat`, cases are compared by pass rate (`3/3 → 1/3`). A stability section shows the
pass rate per case, the unstable cases, and the lowest and highest resolution rate of each run. If these
spreads overlap, the report says that the difference may be chance.

Two prompt versions are seeded per tenant. **v1** is deliberately naive: three sentences, no rules for
hand-off or confirmation. **v2** adds explicit rules: answer only from tool results and articles, which
tool to call for which request with examples, what to ask when data is missing, and when to hand off. v2 is
the active config (ADR-021); evals pick a version with `--prompt`. The code-level safety rules and the confirm
gate apply to both, so v1 is naive only in what the model is told, not in what the system allows. In a database
seeded earlier v1 stays active: switch in the admin, first `is_active` off on v1, then on for v2.

Reports from real-model runs are saved in `evals/reports/` as `<date>-<model>-<a>-vs-<b>.md`. On the
FakeProvider, v1 and v2 give identical results (the echo model ignores the prompt), so a fake comparison
says nothing about the prompts and is not committed as a report.

### From real dialogues to eval candidates (PII scrubber)

> **This has not been run on real customer data.** The demo export
> (`evals/imports/demo_export.jsonl`) is synthetic, like everything else in this repo.

```bash
uv run python manage.py import_conversations evals/imports/demo_export.jsonl \
    --output evals/imports/candidates.jsonl --tenant stadtwerke-musterstadt
```

The command reads an export of dialogues (JSONL: `id`, `language`, `messages` with `role` and `text`).
It keeps only the customer's messages, because in an eval the agent's replies come from the model under
test. It runs them through a rule-based scrubber (`apps/evals/pii.py`) and writes candidates in the
dataset format with an empty `expected`, for a person to label. `validate_dataset` rejects candidates
until they are labelled. The scrubber replaces:

| What | Placeholder |
|---|---|
| E-mail addresses | `<EMAIL>` |
| IBANs (any case, with or without spaces, at least 10 digits; checksum not verified) | `<IBAN>` |
| Account numbers of the demo CRM: customer, contract, meter, invoice (`SM-1001`, `SM-V-5001`, `MZ-000101`) | `<ACCOUNT_NUMBER>` |
| Phone numbers in German and international formats, at least 6 digits | `<PHONE>` |
| Names from `evals/pii_names.txt`, and a capitalised word after Herr, Frau, Mr, Mrs or Ms | `<NAME>` |

The command prints only counts per placeholder, never the replaced values. A broken line is reported by
its number only. The export id is kept as a SHA-256 hash for tracing. Ids are `<prefix>-NN`; pass a new
`--prefix` per import so merged batches don't clash. The command warns when `--output` is outside the
git-ignored `evals/imports/`, and refuses to overwrite the export.

**Known gaps:** street addresses, dates of birth, and names that are neither in the dictionary nor after
a salutation are **not** removed (a test pins the address gap). Rules miss what they don't describe. With
real data, the pipeline would add an NER model, a human review of every candidate before it leaves the
export environment, a keyed hash for the ids, and a DSGVO basis for the processing: purpose, retention
and a data processing agreement with whoever hosts the model.

## Chat API (v1)

Every request carries the tenant's token: `Authorization: Bearer <token>`. Only a sha256 of the
token is stored. Issue (or rotate) one with:

```bash
uv run python manage.py seed_demo
TOKEN=$(uv run python manage.py issue_token stadtwerke-musterstadt)
uv run python manage.py runserver
```

The seeded agent uses the fake provider (an echo, no API key needed). Set the tenant's
`AgentConfig.provider` to `anthropic` in the admin and `ANTHROPIC_API_KEY` in `.env` for a real model.

### Start a conversation

The channel says who the customer is, not the model. `customer_number` is optional; without it,
tools that need a customer ask for it.

```bash
curl -s -X POST localhost:8000/api/v1/conversations \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"customer_number": "SM-1001"}'
# 201 {"id": 1, "status": "open", "customer_number": "SM-1001", "handoff_reason": null, ...}
```

### Send a customer message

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

### Read a conversation with its trace

```bash
curl -s localhost:8000/api/v1/conversations/1 -H "Authorization: Bearer $TOKEN"
# 200 {"id": 1, "status": "open", "messages": [...],
#      "runs": [{"stop_reason": "final_answer", "total_tokens": 42, "cost_usd": null,
#                "kb_articles": [],
#                "steps": [{"index": 0, "kind": "llm_call", "latency_ms": 3, "payload": {...}}]}]}
```

### Errors

| Status | When |
|---|---|
| 400 | invalid body, or `customer_number` not found for this tenant |
| 401 | no token, malformed header, or unknown token |
| 404 | the conversation does not exist **or belongs to another tenant** |
| 409 | `conversation_not_open` (handed off), `conversation_busy` (another message is running), `request_in_progress` (same `X-Request-ID` still running), `request_id_reused` (same id, different message) |
| 429 | the tenant's message rate limit is reached |
| 503 | the tenant has no active agent configuration |

## Project layout

| Path | What |
|---|---|
| `apps/tenants/` | Tenant, AgentConfig (prompt version, provider, tools, limits), token hashing, `seed_demo` |
| `apps/crm_mock/` | Customers, contracts, meter readings, invoices; the data the tools read and write |
| `apps/knowledge/` | KB documents, Postgres FTS search, `load_kb` |
| `apps/conversations/` | Conversation and Message models, the DRF API |
| `apps/agent/llm/` | `LLMProvider` interface, Anthropic and fake providers, retries, pricing |
| `apps/agent/tools/` | Tool registry, the 5 CRM tools with pydantic argument schemas |
| `apps/agent/` | Context Builder, guardrails, agent loop, trace, chat service |
| `apps/evals/` | Dataset schema, runner, checks, judge, comparison, PII scrubber |
| `evals/` | Dataset v1, reports, the synthetic import demo |
| `docs/DEMO.md` | The 3-minute demo script: what to show, type and say, plus fallbacks |
| `docs/DECISIONS.md` | ADRs: one per design decision |
| `docs/LEARNING.md` | Per issue (in Russian): what was built and why, self-check questions, what production would change |

## What is not here

- **No real data and no production use.** Customers, invoices, the KB and all 30 eval cases are made up.
  The German texts were checked by a model, not by a native speaker. Nothing here ran for a real customer.
- **No real dialogues through the PII scrubber.** It shows how such a pipeline would start; it has not seen
  a real export, and it misses addresses and unknown names.
- **No proof that prompt v2 is better, only a hint.** On Claude Opus 5.6, with 3 attempts per case, both
  prompts pass every attempt on [dataset v1](evals/reports/2026-12-24-claude-opus-5-6-cli-v1-vs-v2.md) and on
  the [harder cases](evals/reports/2026-12-24-claude-opus-5-6-cli-hard-cases.md). The judge scores v2 slightly
  higher on dataset v1, and more than half of that gap comes from two cases. v2 is active because it is no
  worse on any check and spells out its rules, not because it is proven better (ADR-021).
- **Not a product.** It is my own take on the problem.
- **Synchronous and simple on purpose:** no streaming, no async views, no task queue, no vector database,
  no agent framework. Each is a deliberate cut, explained in `docs/DECISIONS.md` (ADR-005, ADR-009, ADR-016).
- **Not production-hardened:** no deployment, no real channels (e-mail, WhatsApp, voice), no
  user accounts beyond the Django admin, no DSGVO review. Logs avoid personal data, but nobody has audited it.
- **The judge is not calibrated** against human ratings.
- **Written with Claude Code.** I set the scope (a PRD) and reviewed each diff and its tests.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run python manage.py makemigrations --check --dry-run
uv run pytest
```

Tests run against Postgres (the one from `docker compose`) and use the fake provider only: no network.
GitHub Actions runs the same checks and the quick start on every pull request and on `main`.

## License

[MIT](LICENSE)
