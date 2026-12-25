# support-agent-lab: rules for Claude Code

## Context
Personal project by Oleh. Goal: a Django service showing an AI support agent
(agent loop, tool calling, context management, multi-provider LLM gateway, evals).
The PRD is the source of truth (scope P0/P1/P2, issues B-01..B-15). Do not add features
beyond the PRD without asking. Data is synthetic only. Never claim production use.

Tracking: Linear, team OLE.
Issue titles carry the PRD key, e.g. "[B-05] Agent loop" (OLE-56).

## Workflow
- One Linear issue = one branch `b-XX-short-name`; small commits; reference the issue key.
- `main` takes changes only through a pull request with green CI (jobs `lint` and `test`).
- Exception: Dependabot pull requests need no Linear issue and no `docs/LEARNING.md` entry. Oleh merges them.
- Before each commit: `uv run ruff check`, `uv run ruff format`, `uv run mypy`, `uv run pytest` must pass.
- Work in dependency order from the PRD. If blocked or the spec is ambiguous, STOP and ask.
- Mark acceptance criteria in the issue when done; do not mark done without a test or a manual check.
- Move the Linear issue: In Progress when starting, In Review when the diff is ready, Done after Oleh's review.

## Teach mode (mandatory)
After each issue, append to `docs/LEARNING.md` (in Russian):
1. What was built and why this design.
2. 3 self-check questions about it, with short answers.
3. What would change in production.
Explain non-obvious Python/Django parts in code comments sparingly, in English.
Oleh reviews every diff.

## Architecture rules
- Python 3.15 (latest stable), type hints everywhere, pydantic v2 for DTOs and tool schemas.
- Always use the latest stable versions of libraries, frameworks and images; check before adding.
- Views are thin; logic lives in services (apps/agent/*). Agent runtime has no HTTP dependency.
- Hand-written agent loop. No LangChain, LlamaIndex or agent frameworks.
- Every data access goes through `for_tenant(tenant)`. No cross-tenant queries.
- Write tools require a confirm gate stored in conversation state. Tools are idempotent.
- LLM access only through the LLMProvider interface. Tests use FakeProvider, no network.
- Local runs on a real model use the `claude_cli` provider (`claude -p`, no API key, no saved session).
  It works only with `DJANGO_DEBUG=true`; tests stub the subprocess.
- Secrets only via env; keep `.env.example` current; never commit keys.
- Logs and fixtures contain no real personal data.

## Commands
- `docker compose up -d db` — Postgres
- `docker compose up -d --build --wait` — Postgres and the app in containers, migrated and seeded
- `uv sync` — install
- `uv run python manage.py migrate`
- `uv run pytest`
- `uv run python manage.py llm_ping --provider claude_cli` — one real model call through the local CLI
- `uv run ruff check . && uv run ruff format --check .`
- `uv run mypy` — strict type check of `apps` and `config`

## Decisions
Record non-trivial choices in `docs/DECISIONS.md` (context, decision, alternatives, consequences).

## Do not
- Overengineer (no Celery, no vector DB, no streaming in P0).
- Skip tests for guardrails, tenancy or idempotency.
