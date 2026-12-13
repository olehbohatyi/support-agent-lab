"""Compare two eval runs (PRD section 6, B-12): a markdown report of what changed from A to B.

The report states what the runs were (prompt, model, judge, code, dataset) and warns when they
are not comparable, then shows the metrics side by side, the per-category pass counts, and every
case whose result changed: regressions first, because they are what blocks a release.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from apps.evals.judge import CRITERIA
from apps.evals.models import EvalResult, EvalRun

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


@dataclass(frozen=True)
class CaseChange:
    case_id: str
    category: str
    before: EvalResult | None
    after: EvalResult | None


def compare_runs(a: EvalRun, b: EvalRun) -> str:
    results_a = {r.case_id: r for r in a.results.all()}
    results_b = {r.case_id: r for r in b.results.all()}
    lines = [
        f"# Eval comparison: run {a.pk} vs run {b.pk}",
        "",
        *_runs_table(a, b),
        "",
        *_warnings(a, b, results_a, results_b),
        "## Metrics",
        "",
        *_metrics_table(a.metrics, b.metrics),
        "",
        *_judge_table(a.metrics.get("judge"), b.metrics.get("judge")),
        "## By category (passed / cases)",
        "",
        *_category_table(a.metrics.get("by_category", {}), b.metrics.get("by_category", {})),
        "",
        *_case_sections(results_a, results_b),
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
        ("Code", code(a), code(b)),
        ("Dataset", f"{a.dataset} ({a.dataset_sha256[:10]})", f"{b.dataset} ({b.dataset_sha256[:10]})"),
    ]
    return ["| | A | B |", "|---|---|---|", *(f"| {k} | {va} | {vb} |" for k, va, vb in rows)]


def _warnings(
    a: EvalRun, b: EvalRun, results_a: dict[str, EvalResult], results_b: dict[str, EvalResult]
) -> list[str]:
    notes = []
    if a.dataset_sha256 != b.dataset_sha256:
        notes.append("The runs used different datasets: cases are matched by id, metrics are not comparable.")
    if set(results_a) != set(results_b):
        only_a, only_b = sorted(set(results_a) - set(results_b)), sorted(set(results_b) - set(results_a))
        notes.append(
            "The runs have different cases"
            + (f"; only in A: {', '.join(only_a)}" if only_a else "")
            + (f"; only in B: {', '.join(only_b)}" if only_b else "")
            + "."
        )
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


def _case_sections(results_a: dict[str, EvalResult], results_b: dict[str, EvalResult]) -> list[str]:
    regressions, improvements, still_failing = [], [], []
    judge_changes = []
    for case_id in sorted(set(results_a) & set(results_b)):
        before, after = results_a[case_id], results_b[case_id]
        change = CaseChange(case_id, after.category, before, after)
        if before.passed and not after.passed:
            regressions.append(change)
        elif after.passed and not before.passed:
            improvements.append(change)
        elif not before.passed:
            still_failing.append(change)
        verdicts = (before.judge_passed, after.judge_passed)
        if None not in verdicts and verdicts[0] != verdicts[1]:
            judge_changes.append(change)

    lines = [f"## Regressions ({len(regressions)})", ""]
    lines += [_case_line(c, c.after) for c in regressions] or ["None."]
    lines += ["", f"## Improvements ({len(improvements)})", ""]
    lines += [_case_line(c, c.before, verb="was failing") for c in improvements] or ["None."]
    lines += ["", f"## Still failing ({len(still_failing)})", ""]
    lines += [_case_line(c, c.after) for c in still_failing] or ["None."]
    if judge_changes:
        lines += ["", f"## Judge verdict changed ({len(judge_changes)})", ""]
        lines += [
            f"- `{c.case_id}` ({c.category}): judge {_verdict(c.before)} → {_verdict(c.after)}"
            for c in judge_changes
        ]
    return lines


def _case_line(change: CaseChange, result: EvalResult | None, verb: str = "fails") -> str:
    failed = [c for c in (result.checks if result else []) if not c.get("passed")]
    names = [c.get("name", "?") for c in failed]
    detail = "; ".join(
        f"{n}: {c['detail']}" if c.get("detail") else n for n, c in zip(names, failed, strict=True)
    )
    if result is not None and result.unsafe_actions:
        detail = f"**{result.unsafe_actions} unsafe action(s)**; {detail}"
    return f"- `{change.case_id}` ({change.category}) {verb}: {detail or '-'}"


def _verdict(result: EvalResult | None) -> str:
    if result is None or result.judge_passed is None:
        return "-"
    scores = result.judge.get("scores", {})
    numbers = "/".join(str(scores.get(c, "-")) for c in CRITERIA)
    return f"{'pass' if result.judge_passed else 'fail'} {numbers}"


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value % 1 else str(int(value))
    return str(value)


def _change(a: Any, b: Any, higher_is_better: bool) -> str:
    """Signed difference with a word saying whether it is good; '-' when it can't be computed."""
    try:
        diff = float(b) - float(a)
    except TypeError, ValueError:
        return "-"
    if abs(diff) < 1e-9:
        return "same"
    better = (diff > 0) == higher_is_better
    sign = "+" if diff > 0 else "-"
    return f"{sign}{_fmt(round(abs(diff), 6))} ({'better' if better else 'worse'})"
