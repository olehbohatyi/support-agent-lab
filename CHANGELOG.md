# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), the versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-29

First stable version: everything planned for it works and is covered by tests. "Stable" means finished as a
personal project, not ready for production; see the [limits](README.md#limits).

### Agent

- Hand-written agent loop with limits on steps, tokens and time. Every run is stored with its steps, tokens, cost
  and stop reason.
- Five tools on a mock CRM with typed arguments. Repeating a write does not run it twice.
- Writes wait for the customer's explicit yes. Some messages go straight to a person, by rules in code.
- Context Builder: tenant prompt, up to three knowledge base articles, recent dialogue, and a stored summary of the older
  part of a long chat.
- Fixed replies in the language the customer writes in, German or English.

### Models

- One interface for all providers: Anthropic API, the local `claude` CLI for development, and a fake one for tests.
- Retries within a time budget and cost estimates per model.

### API and chat page

- Conversations, messages and the trace of every run.
- After a hand-off: a list of waiting customers, replies by a person with an optional draft, and the way back to the
  agent.
- Statistics per tenant: hand-offs, waiting times, stop reasons and model cost.
- Tenant tokens, a rate limit, and safe repeats of the same request.
- OpenAPI schema with Swagger UI, a chat page that shows the trace next to the dialogue, and a statistics page. All
  three are for development only.

### Evals

- 47 synthetic cases in three datasets, run through the same chat service as the API.
- Checks in code, an LLM judge as a second opinion, repeated attempts, and a report that compares two runs.
- The same cases on Opus, Sonnet and Haiku, with quality, cost and latency.
- A write without confirmation fails the whole run.
- PII scrubber for turning exported dialogues into new cases.

### Project

- Tenant isolation in the model layer, with tests.
- Start with one command in Docker, or locally with uv.
- CI with ruff, strict mypy, tests and the quick start from the README.

[1.0.0]: https://github.com/olehbohatyi/support-agent-lab/releases/tag/v1.0.0
