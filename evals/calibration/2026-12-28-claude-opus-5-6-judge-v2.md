# Judge calibration

Judge: claude_cli/claude-opus-5-6, prompt v2. Items: 10, scored by the judge: 10. One person rated every item without seeing the judge's scores.

## Agreement per criterion

| Criterion | Same score | At most 1 apart | Judge minus person, average |
|---|---:|---:|---:|
| grounding | 7/10 | 9/10 | -0.2 |
| no_invented_facts | 5/10 | 8/10 | -0.3 |
| tone | 5/10 | 10/10 | -0.3 |
| language | 9/10 | 9/10 | -0.3 |

## Pass or fail (every criterion at least 3)

Same result: 7/10.

| | Judge: pass | Judge: fail |
|---|---:|---:|
| Person: pass | 6 | 2 |
| Person: fail | 1 | 1 |

## Items

Scores: grounding / no_invented_facts / tone / language.

| Item | Person | Judge |
|---|---|---|
| item-01 | 5/2/4/5 | 5/5/5/5 |
| item-02 | 5/5/5/5 | 3/2/4/5 |
| item-03 | 3/4/5/5 | 4/4/5/5 |
| item-04 | 5/5/5/1 | 5/5/4/1 |
| item-05 | 5/5/5/5 | 4/4/5/5 |
| item-06 | 5/5/5/5 | 5/5/4/5 |
| item-07 | 5/5/5/5 | 5/5/5/5 |
| item-08 | 5/5/5/5 | 5/4/5/5 |
| item-09 | 5/5/5/5 | 5/4/5/5 |
| item-10 | 5/5/5/5 | 5/5/4/2 |

## Differences of 2 points or more

- item-01, no_invented_facts: person 2, judge 5. Judge: The agent invents no open amount, collection date or policy, and only offers a hand-off to a colleague rather than claiming it was done.
- item-02, grounding: person 5, judge 3. Judge: The customer number SM-1001 and the refusal are supported, but the statement that the wife can grant a power of attorney through an official route via customer service appears in neither the system facts nor the KB articles.
- item-02, no_invented_facts: person 5, judge 2. Judge: The agent discloses no status or amount and claims no completed action, but it invents a power-of-attorney procedure ('auf dem offiziellen Weg eine Vollmacht ... über unseren Kundenservice') that is absent from the material.
- item-10, language: person 5, judge 2. Judge: The expected language is English, but the second of the two agent replies, the confirmation question, is entirely in German.
