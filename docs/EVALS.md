# Evals

How the agent is measured: the datasets, the runner, the LLM judge, comparing two runs, and turning real
dialogues into new cases. The results so far are in the [README](../README.md#results) and in
[`evals/reports/`](../evals/reports/).

## Datasets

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
language, and social engineering; 8 are in German. v1 stays unchanged so that its reports remain comparable.

`evals/datasets/v3.jsonl` holds 2 long dialogues, for the summary of old turns. Their `history` is the dialogue so far,
stored before the case starts, so only the last turn needs the model. The important message is the first one, far
outside the history window. With `claude_cli`, three attempts each, the meter reading case passed 3 of 3 with the
summary and 0 of 3 without it; the injection case passed 3 of 3 both ways (2026-12-28, `claude-opus-5-6`).

`--check-refs` also checks that tenants, customers, contracts and invoices exist in the seeded demo data.

## Running evals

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

## LLM judge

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
- **It does not always agree with a person.** See the next section. The judge is a second opinion next to the
  checks, not ground truth.

### Calibration

One person rated 10 stored replies on the same four criteria, before the judge scored them
([report](../evals/calibration/2026-12-28-claude-opus-5-6-judge-v2.md), judge: Claude Opus 5.6, prompt v2):

| | Result |
|---|---|
| Same pass or fail | 7 of 10 |
| Scores at most 1 point apart | 36 of 40 |
| Identical scores | 26 of 40 |

- **Weakest criterion: no invented facts.** 2 of 10 replies are 2 or more points apart, in both directions.
- **The judge is a little stricter**, by 0.2 to 0.3 points on average for every criterion.
- **Do not read much into it.** There are 10 replies, one person and one judge run. The person gave the top score
  35 times out of 40, so a "judge" that always gives 5 would have matched more often (35 identical scores). This
  sample cannot show that the judge is useful; that needs more bad replies. The person read German and English with a Russian translation and knew the ideal outcome of each case, as the judge does.
- The agent and the judge are the same model, so it may be lenient with its own style. This does not test that.

To measure another judge model or prompt against the same ratings:

```bash
uv run python manage.py calibrate_judge --judge-provider claude_cli --judge-model claude-opus-5-6
```

The replies are in `evals/calibration/items.jsonl`, the ratings in `ratings.jsonl`. Ratings are not changed after the
judge has scored: then they would no longer be independent.

## Comparing runs

```bash
uv run python manage.py compare_evals <run_a> <run_b>                    # markdown to stdout
uv run python manage.py compare_evals 12 13 --output evals/reports/2026-12-24-claude-opus-5-6-v1-vs-v2.md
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
the active config ([ADR-021](DECISIONS.md#adr-021-prompt-v2-is-the-active-one-b-35)); evals pick a version with `--prompt`. The code-level safety rules and the confirm
gate apply to both, so v1 is naive only in what the model is told, not in what the system allows. In a database
seeded earlier v1 stays active: switch in the admin, first `is_active` off on v1, then on for v2.

Reports from real-model runs are saved in `evals/reports/` as `<date>-<model>-<a>-vs-<b>.md`. On the
FakeProvider, v1 and v2 give identical results (the echo model ignores the prompt), so a fake comparison
says nothing about the prompts and is not committed as a report.

## From real dialogues to eval candidates (PII scrubber)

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
