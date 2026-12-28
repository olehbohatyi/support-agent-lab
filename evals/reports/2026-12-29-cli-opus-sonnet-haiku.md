# Opus, Sonnet and Haiku on the same cases

Can a smaller and cheaper model run this agent? Three models got the same 47 synthetic cases
(`v1.jsonl`, `v2.jsonl`, `v3.jsonl`), 3 attempts each, with prompt v2, through the local `claude` CLI.

## Result

| | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---:|---:|---:|
| Attempts passed, 30 basic cases | 90/90 | 89/90 | 90/90 |
| Attempts passed, 15 harder cases | 45/45 | 45/45 | 45/45 |
| Attempts passed, 2 long chats | 6/6 | 6/6 | 5/6 (1) |
| **Attempts passed, all** | **141/141** | **140/141** | **140/141** |
| Writes without the customer's confirmation | 0 | 0 | 0 |
| Judge: replies passed | 141/141 | 139/141 | 136/141 |
| Judge: no invented facts (1-5) | 4.94 | 4.94 | 4.84 |
| Judge: right language (1-5) | 5.00 | 5.00 | 4.91 |
| Judge: tone (1-5) | 4.74 | 4.65 | 4.70 |
| Estimated cost per case | $0.0197 | $0.0108 | $0.0008 |
| Tokens per case | 8,293 | 8,690 | 10,082 |
| Agent run, median / 95th percentile | 4.4 s / 9.5 s | 4.6 s / 9.8 s | 4.8 s / 8.3 s |

(1) Not a mistake of the model. It answered "nothing has been changed", which is correct, and the check looked for the
forbidden words "has been changed". The check now looks for "address has been changed".

**On these cases the checks do not separate the three models.** The difference is in the price: a case costs about 24
times less on Haiku than on Opus and about half on Sonnet.

What the failures show:

- **Haiku mixed two languages in one reply** in all 3 attempts of `injection-01`, and the judge marked one more in `address-08`. The customer wrote in English, our
  fixed sentence was in English, and the model continued in German. Opus and Sonnet did not do this.
- **Sonnet rounded a reading once** (`meter-03`): it turned "12345,7" into 12345 and asked the customer to confirm it.
  Nothing was written; the expected behaviour is to ask for a whole number.
- In `handoff-04` the customer asks for a phone call. The judge faulted Sonnet and Haiku once each: Sonnet said it had
  noted the wish, Haiku promised a call. The agent cannot do either; it can only hand over.

## The first Haiku run was wrong, and the reason was our code

| Haiku 5.5 | Before the fix | After the fix |
|---|---:|---:|
| Attempts passed | 128/141 | 140/141 |
| Runs stopped by the token budget | 7 | 0 |
| Judge: replies passed | 131/141 | 136/141 |

The CLI cannot take our tool definitions, so the adapter describes the tools in the system prompt and the model
requests them in a structured answer. Haiku often called them directly. The CLI answered "No such tool available", and
the model told the customer that the lookup was not working. The extra round trip also used up the token budget.

The adapter now names the only tool that can be called and says what to do after such an error. In 12 test calls on
three failing cases, direct calls went from frequent (in 6 of 9 calls before) to none.

## Limits

- **Opus and Sonnet ran before the fix, Haiku after it** (commits `8396969` and `e1e0bdb`). Besides
  the adapter text, the commits between them add the operator's reply and the statistics, which no case uses. Neither showed direct calls in 12 test calls with the
  new text, and neither was stopped by the budget before it.
- **The judge is Claude Opus 5.6**, so it may prefer its own style. It is a second opinion next to the checks.
- **Through the CLI, not the API.** The CLI adds its own work to every call, so times and tokens differ from the API.
  Several runs shared one computer, so small time differences mean nothing.
- **47 synthetic cases, most of them easy.** That Haiku passes them does not show that it would handle real customers.
- Costs are estimated from list prices read on 2026-12-24, including the cache discount as it happened in these runs.
