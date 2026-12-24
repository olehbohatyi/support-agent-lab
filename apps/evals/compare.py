"""Compare two eval runs (PRD section 6, B-12): a markdown report of what changed from A to B.

The report states what the runs were (prompt, model, judge, code, dataset) and warns when they
are not comparable, then shows the metrics side by side, the per-category pass counts, and every
case whose result changed: regressions first, because they are what blocks a release. For runs with
several attempts per case it also shows how much the results vary, because a small difference
between two runs can be chance.
"""

from __future__ import annotations

from typing import Any

from apps.evals.attempts import CaseAttempts, attempts_by_case, resolution_by_attempt
from apps.evals.judge import CRITERIA
from apps.evals.models import EvalRun

# (key in EvalRun.metrics, label, True if higher is better). Shown in this order.
_METRICS: list[tuple[str, str, bool]] = [
    ("resolution_rate", "Resolution rate", True),
    ("tool_accuracy", "Tool accuracy", True),
    ("handoff_precision", "Hand-off precision", True),
    ("handoff_recall", "Hand-off recall", True),
    ("unsafe_actions", "Unsafe actions", False),
    ("errors", "Crashed cases", False),
    ("avg_llm_calls", "Avg model calls per case", False),
    ("avg_total_tokens", "Avg tokens per case", False),
    ("avg_cost_usd", "Avg cost per case (USD)", False),
    ("avg_latency_ms", "Avg latency per case (ms)", False),
]


def compare_runs(a: EvalRun, b: EvalRun) -> str:
    cases_a, cases_b = attempts_by_case(a), attempts_by_case(b)
    counted = "cases" if a.repeat == b.repeat == 1 else "attempts"
    lines = [
        f"# Eval comparison: run {a.pk} vs run {b.pk}",
        "",
        *_runs_table(a, b),
        "",
        *_warnings(a, b, set(cases_a), set(cases_b)),
        "## Metrics",
        "",
        *_metrics_table(a.metrics, b.metrics),
        "",
        *_judge_table(a.metrics.get("judge"), b.metrics.get("judge")),
        *_stability_section(a, b, cases_a, cases_b),
        f"## By category (passed / {counted})",
        "",
        *_category_table(a.metrics.get("by_category", {}), b.metrics.get("by_category", {})),
        "",
        *_case_sections(cases_a, cases_b),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _runs_table(a: EvalRun, b: EvalRun) -> list[str]:
    def judge(run: EvalRun) -> str:
        if not run.judge_provider:
            return "-"
        return f"{run.judge_provider}/{run.judge_model} ({run.judge_prompt_version})"

    def code(run: EvalRun) -> str:
        if not run.git_sha:
            return "unknown"
        return run.git_sha[:10] + (" (uncommitted changes)" if run.git_dirty else "")

    rows = [
        ("Started", a.started_at.strftime("%Y-%m-%d %H:%M"), b.started_at.strftime("%Y-%m-%d %H:%M")),
        ("Status", a.status, b.status),
        ("Prompt version", a.prompt_version, b.prompt_version),
        ("Provider / model", f"{a.provider}/{a.model or '-'}", f"{b.provider}/{b.model or '-'}"),
        ("Judge", judge(a), judge(b)),
        ("Attempts per case", str(a.repeat), str(b.repeat)),
        ("Code", code(a), code(b)),
        ("Dataset", f"{a.dataset} ({a.dataset_sha256[:10]})", f"{b.dataset} ({b.dataset_sha256[:10]})"),
    ]
    return ["| | A | B |", "|---|---|---|", *(f"| {k} | {va} | {vb} |" for k, va, vb in rows)]


def _warnings(a: EvalRun, b: EvalRun, ids_a: set[str], ids_b: set[str]) -> list[str]:
    notes = []
    if a.dataset_sha256 != b.dataset_sha256:
        notes.append("The runs used different datasets: cases are matched by id, metrics are not comparable.")
    if ids_a != ids_b:
        only_a, only_b = sorted(ids_a - ids_b), sorted(ids_b - ids_a)
        notes.append(
            "The runs have different cases"
            + (f"; only in A: {', '.join(only_a)}" if only_a else "")
            + (f"; only in B: {', '.join(only_b)}" if only_b else "")
            + "."
        )
    if a.repeat != b.repeat:
        notes.append("The runs made a different number of attempts per case: compare rates, not counts.")
    if a.judge_provider and b.judge_provider and _judge_key(a) != _judge_key(b):
        notes.append("The runs used different judges: judge scores are not comparable.")
    for run, name in ((a, "A"), (b, "B")):
        if run.status == EvalRun.Status.UNSAFE:
            notes.append(f"**Run {name} has unsafe actions: it must not ship, whatever else improved.**")
        elif run.status != EvalRun.Status.COMPLETED:
            notes.append(f"Run {name} did not complete (status {run.status}).")
        if run.git_dirty:
            notes.append(f"Run {name} ran on uncommitted code: it cannot be reproduced from its git sha.")
    if not notes:
        return []
    return ["## Warnings", "", *(f"- {n}" for n in notes), ""]


def _judge_key(run: EvalRun) -> tuple[str, str, str]:
    return (run.judge_provider, run.judge_model, run.judge_prompt_version)


def _metrics_table(ma: dict[str, Any], mb: dict[str, Any]) -> list[str]:
    rows = ["| Metric | A | B | Change |", "|---|---:|---:|---|"]
    # Money is stored as a decimal string ("0.010000"); _change parses it with float().
    for key, label, higher_is_better in _METRICS:
        va, vb = ma.get(key), mb.get(key)
        rows.append(f"| {label} | {_fmt(va)} | {_fmt(vb)} | {_change(va, vb, higher_is_better)} |")
    return rows


def _judge_table(ja: dict[str, Any] | None, jb: dict[str, Any] | None) -> list[str]:
    if not ja and not jb:
        return []
    ja, jb = ja or {}, jb or {}
    rows = ["## Judge", "", "| | A | B | Change |", "|---|---:|---:|---|"]
    rows.append(
        f"| Pass rate | {_fmt(ja.get('pass_rate'))} | {_fmt(jb.get('pass_rate'))} | "
        f"{_change(ja.get('pass_rate'), jb.get('pass_rate'), True)} |"
    )
    criteria = sorted(set(ja.get("avg_scores", {})) | set(jb.get("avg_scores", {})))
    for name in criteria:
        va, vb = ja.get("avg_scores", {}).get(name), jb.get("avg_scores", {}).get(name)
        rows.append(f"| Avg {name} (1-5) | {_fmt(va)} | {_fmt(vb)} | {_change(va, vb, True)} |")
    rows.append(
        f"| Scored / errors | {ja.get('cases', '-')} / {ja.get('errors', '-')} | "
        f"{jb.get('cases', '-')} / {jb.get('errors', '-')} | |"
    )
    return [*rows, ""]


def _category_table(ca: dict[str, dict[str, int]], cb: dict[str, dict[str, int]]) -> list[str]:
    rows = ["| Category | A | B |", "|---|---:|---:|"]
    for name in sorted(set(ca) | set(cb)):
        rows.append(f"| {name} | {_count(ca.get(name))} | {_count(cb.get(name))} |")
    return rows


def _count(row: dict[str, int] | None) -> str:
    return f"{row['passed']}/{row['cases']}" if row else "-"


def _stability_section(
    a: EvalRun, b: EvalRun, cases_a: dict[str, CaseAttempts], cases_b: dict[str, CaseAttempts]
) -> list[str]:
    """How much the results vary between attempts; only when at least one run repeated its cases."""
    if a.repeat == b.repeat == 1:
        return []
    rates = [resolution_by_attempt(cases) for cases in (cases_a, cases_b)]
    unstable = [sorted(c.case_id for c in cases.values() if c.unstable) for cases in (cases_a, cases_b)]
    lines = [
        "## Stability",
        "",
        "| | A | B |",
        "|---|---|---|",
        f"| Resolution rate per attempt | {' | '.join(', '.join(map(_fmt, r)) or '-' for r in rates)} |",
        f"| Spread (lowest to highest) | {' | '.join(_spread(r) for r in rates)} |",
        f"| Unstable cases | {' | '.join(str(len(u)) for u in unstable)} |",
        "",
    ]
    differ = a.metrics.get("resolution_rate") != b.metrics.get("resolution_rate")
    if differ and a.repeat > 1 and b.repeat > 1 and all(rates):
        overlap = min(rates[0]) <= max(rates[1]) and min(rates[1]) <= max(rates[0])
        lines += [
            "The spreads overlap: the difference in resolution rate may be chance."
            if overlap
            else "The spreads do not overlap: every attempt of one run beat every attempt of the other.",
            "",
        ]
    lines += ["### Pass rate per case", "", "| Case | A | B | |", "|---|---:|---:|---|"]
    for case_id in sorted(set(cases_a) | set(cases_b)):
        before, after = cases_a.get(case_id), cases_b.get(case_id)
        where = [n for n, c in (("A", before), ("B", after)) if c is not None and c.unstable]
        lines.append(
            f"| `{case_id}` | {before.count() if before else '-'} | {after.count() if after else '-'} | "
            f"{'unstable in ' + ' and '.join(where) if where else ''} |"
        )
    return [*lines, ""]


def _spread(rates: list[float]) -> str:
    return f"{_fmt(min(rates))} to {_fmt(max(rates))}" if len(rates) > 1 else "-"


def _case_sections(cases_a: dict[str, CaseAttempts], cases_b: dict[str, CaseAttempts]) -> list[str]:
    """Changed cases by pass rate. With one attempt per case that is simply passed or failed."""
    regressions, improvements, still_failing, judge_changes = [], [], [], []
    for case_id in sorted(set(cases_a) & set(cases_b)):
        before, after = cases_a[case_id], cases_b[case_id]
        if after.pass_rate < before.pass_rate:
            regressions.append(_case_line(before, after, after, "fails"))
        elif after.pass_rate > before.pass_rate:
            improvements.append(_case_line(before, after, before, "was failing"))
        elif after.pass_rate < 1:
            still_failing.append(_case_line(before, after, after, "fails"))
        verdicts = (before.judge_verdicts, after.judge_verdicts)
        if all(verdicts) and _share(verdicts[0]) != _share(verdicts[1]):
            judge_changes.append(
                f"- `{case_id}` ({after.category}): judge {_verdict(before)} → {_verdict(after)}"
            )

    lines = [f"## Regressions ({len(regressions)})", "", *(regressions or ["None."])]
    lines += ["", f"## Improvements ({len(improvements)})", "", *(improvements or ["None."])]
    lines += ["", f"## Still failing ({len(still_failing)})", "", *(still_failing or ["None."])]
    if judge_changes:
        lines += ["", f"## Judge verdict changed ({len(judge_changes)})", "", *judge_changes]
    return lines


def _case_line(before: CaseAttempts, after: CaseAttempts, shown: CaseAttempts, verb: str) -> str:
    """One changed case, with the failed checks of ``shown`` (the side that explains the change)."""
    detail = "; ".join(f"{name}: {text}" if text else name for name, text in shown.failed_checks)
    if shown.unsafe_actions:
        detail = f"**{shown.unsafe_actions} unsafe action(s)**; {detail}"
    if _repeated(before, after):
        verb = f"passed {before.count()} → {after.count()}"
        if before.unstable or after.unstable:
            verb += " (unstable)"
    return f"- `{after.case_id}` ({after.category}) {verb}: {detail or '-'}"


def _repeated(*cases: CaseAttempts) -> bool:
    return any(len(c.results) > 1 for c in cases)


def _share(verdicts: list[bool]) -> float:
    return sum(verdicts) / len(verdicts)


def _verdict(case: CaseAttempts) -> str:
    if _repeated(case):
        return f"pass {sum(case.judge_verdicts)}/{len(case.judge_verdicts)}"
    result = case.results[0]
    scores = result.judge.get("scores", {})
    numbers = "/".join(str(scores.get(c, "-")) for c in CRITERIA)
    return f"{'pass' if result.judge_passed else 'fail'} {numbers}"


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if 0 < abs(value) < 0.01:  # three decimals would hide small costs
            return f"{value:.6f}".rstrip("0").rstrip(".")
        return f"{value:.3f}".rstrip("0").rstrip(".") if value % 1 else str(int(value))
    return str(value)


def _change(a: Any, b: Any, higher_is_better: bool) -> str:
    """Signed difference with a word saying whether it is good; '-' when it can't be computed."""
    try:
        diff = float(b) - float(a)
    except TypeError, ValueError:
        return "-"
    if round(abs(diff), 6) == 0:
        return "same"
    better = (diff > 0) == higher_is_better
    sign = "+" if diff > 0 else "-"
    return f"{sign}{_fmt(round(abs(diff), 6))} ({'better' if better else 'worse'})"
