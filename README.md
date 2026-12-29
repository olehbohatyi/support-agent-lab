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
> written with Claude Code and reviewed by me. See [Limits](#limits).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/chat-dark.gif">
  <img src="docs/images/chat-light.gif" alt="Recording of the chat page. The customer reports a gas meter reading of 8250 kWh, the agent asks for confirmation, the customer says yes and the change is saved. Then the agent looks up the last invoice. On the right, the trace grows with every run: model calls, tool calls, tokens and cost.">
</picture>

*A real dialogue with Claude Opus 5.6 on synthetic data, with the waiting time cut. Nothing is written until the
customer says "Yes". On the right, the trace of each run.*

## Architecture

```mermaid
flowchart LR
    client([Channel / curl]) -->|Bearer token| api[DRF views<br/>apps/conversations/api.py]
    api --> service[Chat service<br/>apps/agent/service.py]
    evals[Eval runner<br/>run_evals] --> service
    service --> rules{Guardrails<br/>hand-off rules,<br/>confirm gate}
    rules -->|keyword hand-off| human([Person])
    rules --> context[Context Builder<br/>prompt + KB top 3 +<br/>summary + history]
    context --> loop[Agent loop<br/>steps, token budget,<br/>stop reasons, trace]
    loop <--> gateway[LLMProvider<br/>Anthropic / Claude CLI / Fake]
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
- **After a hand-off a person answers and can give the conversation back.** The agent stays silent until then, and
  afterwards knows what the operator wrote. Meanwhile the model helps only with words: `POST …/suggest` drafts a
  reply. It has no tools, stores nothing and sends nothing.
- **The knowledge base is a folder of markdown files per tenant** (`<name>.de.md` / `<name>.en.md` in `kb/`),
  loaded with `manage.py load_kb` and searched with Postgres full-text search. The top 3 articles go into the
  prompt; the customer's language is preferred, but a clearly better match in the other one wins.
- **Every run leaves a trace:** each model call and tool call with tokens, cost and latency, readable through
  the API and the Django admin.

## Quick start

Requires Docker, [uv](https://docs.astral.sh/uv/) 0.14 or newer (`uv self update`) and `openssl`. uv installs
Python 3.15.3 if it's missing.
After `git clone https://github.com/olehbohatyi/support-agent-lab && cd support-agent-lab`:

```bash
sed "s/^POSTGRES_PASSWORD=$/POSTGRES_PASSWORD=$(openssl rand -hex 16)/" .env.example > .env
docker compose up -d --wait db
uv run python manage.py migrate
uv run python manage.py seed_demo
uv run python manage.py run_evals --prompt v2
```

The first line creates `.env` with a random database password; with `DJANGO_DEBUG=true` Django uses a dev
secret key. If port 5432 is taken, change `POSTGRES_PORT` in `.env`. The last command runs the first 30 eval cases
on the fake model (no API key needed) and prints a pass/fail line per case and the run metrics. On the
fake model most behaviour checks fail by design: it only repeats the customer, so this proves the pipeline,
not the agent.

### Only Docker

To look at the project without installing Python or uv, start everything in containers. The first start builds
the image, then migrates and seeds the database:

```bash
sed "s/^POSTGRES_PASSWORD=$/POSTGRES_PASSWORD=$(openssl rand -hex 16)/" .env.example > .env   # if there is no .env yet
docker compose up -d --build --wait
docker compose exec app python manage.py issue_token stadtwerke-musterstadt
```

Paste the token into <http://localhost:8000/chat/>. If port 8000 is taken, change `APP_PORT` in `.env`.
`docker compose down` stops it and keeps the data. This is a development setup
([ADR-024](docs/DECISIONS.md#adr-024-one-development-image-started-by-docker-compose-b-41)); the `claude_cli`
provider does not work inside the container.

## Demo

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

The hand-off is a rule in code and works without a model. Answers from the knowledge base, tool calls and the
confirmation step need a real one. One flag switches both demo tenants to it:

```bash
uv run python manage.py seed_demo --provider claude_cli   # back to the echo: --provider fake
```

- `claude_cli` runs the `claude` CLI installed and signed in on this computer. It needs no key and is for development only.
- `anthropic` calls the API and needs `ANTHROPIC_API_KEY` in `.env`.

The provider is a field of the tenant's agent config, so the Django admin can also change it for one tenant.

**In the browser:** with the server running, open <http://localhost:8000/chat/>, paste a token from `issue_token`
and pick a customer. The dialogue is on the left, the steps, tools, tokens and stop reason of every run on the
right. After a hand-off you can write as the operator, ask for a draft, and give the conversation back to the agent.
"With a person" lists the conversations that wait for an operator. The page exists only with
`DJANGO_DEBUG=true`; the token stays in the open tab and a reload forgets it.
<http://localhost:8000/statistics/> shows one tenant's numbers: conversations, the share handed to a person, waiting
times, how runs ended and what the model cost. Eval runs are not in them.
The API itself can be tried in Swagger UI at <http://localhost:8000/api/docs/>, also development only.

[docs/DEMO.md](docs/DEMO.md) is the full 3-minute walkthrough.

## Results

Prompt v1 (three sentences) against prompt v2 (explicit rules) on Claude Opus 5.6 through the CLI,
45 synthetic cases, 3 attempts per case:

| | v1 | v2 |
|---|---:|---:|
| Attempts passed, [30 basic cases](evals/reports/2026-12-24-claude-opus-5-6-cli-v1-vs-v2.md) | 90/90 | 90/90 |
| Attempts passed, [15 harder cases](evals/reports/2026-12-24-claude-opus-5-6-cli-hard-cases.md) | 45/45 | 45/45 |
| Writes without the customer's confirmation | 0 | 0 |
| Judge, no invented facts (1-5), basic / harder | 4.76 / 4.96 | 4.89 / 4.98 |
| Tokens per case, basic / harder | 6186 / 10330 | 6587 / 11152 |

**There is no proof that v2 is better, only a hint:** more than half of the judge's gap on the basic cases comes
from two cases. v2 is active because it is no worse on any check and spells out its rules
([ADR-021](docs/DECISIONS.md#adr-021-prompt-v2-is-the-active-one-b-35)). Both datasets are now too easy to
separate the two prompts.

**Long chats:** the summary of old messages does make a difference. A meter reading given at the start of a long
dialogue was used correctly in 3 of 3 attempts with it and in 0 of 3 without it. How the evals work: [docs/EVALS.md](docs/EVALS.md).

**A smaller model passes the same checks for much less money.** All 47 cases, 3 attempts each, prompt v2:

| | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---:|---:|---:|
| Attempts passed | 141/141 | 140/141 | 140/141 |
| Replies the judge passed | 141/141 | 139/141 | 136/141 |
| Estimated cost per case | $0.0197 | $0.0108 | $0.0008 |

Haiku first scored 128: our CLI adapter had confused it, and reading the traces showed that. Its remaining weak spot is
mixing two languages in one reply. The cases are synthetic and mostly easy, and the judge is Opus itself, so this is a
reason to try a smaller model, not a proof. [Report](evals/reports/2026-12-29-cli-opus-sonnet-haiku.md).

## Limits

- **No real data and no production use.** Customers, invoices, the knowledge base and all eval cases are made
  up. The German texts were checked by a model, not by a native speaker.
- **The LLM judge is only a second opinion.** On 10 replies rated by one person it reached the same pass or fail
  in 7 ([report](evals/calibration/2026-12-28-claude-opus-5-6-judge-v2.md)). That is too few to correct its scores.
- **The direct Anthropic API provider has never made a live call.** It is covered by tests with a stubbed client. Every
  run on a real model here went through the local `claude` CLI.
- **The PII scrubber has not seen a real export**, and it misses addresses and unknown names.
- **Synchronous and simple on purpose:** no streaming, no async views, no task queue, no vector database, no
  agent framework. Each is a deliberate cut, explained in [docs/DECISIONS.md](docs/DECISIONS.md)
  (ADR-005, ADR-009, ADR-016).
- **Operators are not separate users.** They use the same tenant token as the chat, so the project does not record
  who wrote a reply.
- **Not production-hardened:** no deployment, no real channels (e-mail, WhatsApp, voice), no user accounts
  beyond the Django admin, no DSGVO review. Logs avoid personal data, but nobody has audited it.

## Project layout

| Path | What |
|---|---|
| `apps/agent/` | Context Builder, summary of long chats, guardrails, agent loop, trace, chat service, hand-over to a person, drafts for the operator, statistics |
| `apps/agent/llm/` | `LLMProvider` interface; Anthropic, Claude CLI and fake providers; retries, pricing |
| `apps/agent/tools/` | Tool registry, the 5 tools with pydantic argument schemas |
| `apps/conversations/` | Conversation and Message models, the DRF API, the chat and statistics pages |
| `apps/crm_mock/` | Customers, contracts, meter readings, invoices |
| `apps/evals/` | Dataset schema, runner, checks, judge, comparison, PII scrubber |
| `apps/knowledge/` | FAQ articles, Postgres full-text search, `load_kb` |
| `apps/tenants/` | Tenant, agent config (prompt, provider, tools, limits), API tokens, `seed_demo` |
| `evals/` | Datasets, reports, the synthetic import demo |
| `kb/` | The demo FAQ of both tenants in German and English |

## Documentation

- [Chat API](docs/API.md): endpoints, confirmation, idempotent retries, operator replies, drafts, statistics, errors
- [Evals](docs/EVALS.md): datasets, checks, LLM judge, comparing runs, PII scrubber
- [Demo script](docs/DEMO.md): what to show, type and say in 3 minutes
- [Decisions](docs/DECISIONS.md): one ADR per design decision
- [Changelog](CHANGELOG.md): what is in each version
- [Learning notes](docs/LEARNING.md) (in Russian): what was built in each step and why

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
