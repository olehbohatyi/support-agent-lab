"""Results of one eval run grouped by case: how often each one passed.

With ``run_evals --repeat N`` a case has N results. A model does not answer the same way twice, so
a case can pass in some attempts and fail in others: it is *unstable*, and one run of it proves little.
"""

from __future__ import annotations

from dataclasses import dataclass

from apps.evals.models import EvalResult, EvalRun


@dataclass(frozen=True)
class CaseAttempts:
    case_id: str
    category: str
    results: list[EvalResult]  # never empty, in attempt order

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def pass_rate(self) -> float:
        return self.passed / len(self.results)

    @property
    def unstable(self) -> bool:
        return 0 < self.passed < len(self.results)

    @property
    def unsafe_actions(self) -> int:
        return sum(r.unsafe_actions for r in self.results)

    @property
    def judge_verdicts(self) -> list[bool]:
        """Verdicts of the attempts that the judge scored; empty without a judge."""
        return [r.judge_passed for r in self.results if r.judge_passed is not None]

    @property
    def failed_checks(self) -> list[tuple[str, str]]:
        """(name, detail) of every failed check over all attempts, each listed once."""
        failed = [
            (c.get("name", "?"), c.get("detail", ""))
            for r in self.results
            for c in r.checks
            if not c["passed"]
        ]
        return list(dict.fromkeys(failed))

    def count(self) -> str:
        return f"{self.passed}/{len(self.results)}"


def attempts_by_case(run: EvalRun) -> dict[str, CaseAttempts]:
    grouped: dict[str, CaseAttempts] = {}
    for result in run.results.order_by("case_id", "attempt"):
        case = grouped.setdefault(result.case_id, CaseAttempts(result.case_id, result.category, []))
        case.results.append(result)
    return grouped


def resolution_by_attempt(cases: dict[str, CaseAttempts]) -> list[float]:
    """The resolution rate of each pass over the dataset. How far they are apart is the spread."""
    passes: dict[int, list[bool]] = {}
    for case in cases.values():
        for result in case.results:
            passes.setdefault(result.attempt, []).append(result.passed)
    return [round(sum(p) / len(p), 3) for _, p in sorted(passes.items())]
