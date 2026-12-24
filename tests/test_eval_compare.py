"""The compare_evals command: the markdown report of two runs, and prompt v2 next to v1."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from django.core.management import CommandError, call_command

from apps.evals.compare import compare_runs
from apps.evals.models import EvalResult, EvalRun
from apps.evals.runner import RunOptions, run_evals
from apps.tenants.models import AgentConfig, Tenant
from apps.tenants.seed import seed_demo

V1 = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1.jsonl"


def _run(prompt: str, results: dict[str, dict[str, Any]], **fields: Any) -> EvalRun:
    """An EvalRun with hand-made results: {case_id: {"passed": ..., "checks": [...], ...}}."""
    tenant = Tenant.objects.get(slug="stadtwerke-musterstadt")
    passed = sum(1 for r in results.values() if r.get("passed"))
    run = EvalRun.objects.create(
        dataset="v1.jsonl",
        dataset_sha256=fields.pop("dataset_sha256", "a" * 64),
        git_sha="0123456789abcdef",
        git_dirty=False,
        prompt_version=prompt,
        provider="anthropic",
        model="claude-opus-5-6",
        status=fields.pop("status", EvalRun.Status.COMPLETED),
        metrics={
            "cases": len(results),
            "passed": passed,
            "resolution_rate": round(passed / len(results), 3),
            "unsafe_actions": sum(r.get("unsafe_actions", 0) for r in results.values()),
            "handoff_precision": None,
            "avg_cost_usd": "0.010000",
            "by_category": {"faq": {"cases": len(results), "passed": passed}},
            **fields.pop("metrics", {}),
        },
        **fields,
    )
    for case_id, values in results.items():
        EvalResult.objects.create(
            tenant=tenant, run=run, case_id=case_id, category="faq", language="de", **values
        )
    return run


def _failing(name: str, detail: str) -> dict[str, Any]:
    return {"passed": False, "checks": [{"name": name, "passed": False, "detail": detail}]}


@pytest.fixture
def seeded(db: None) -> None:
    seed_demo()


def test_the_report_shows_metrics_and_every_changed_case(seeded: None) -> None:
    a = _run(
        "v1",
        {
            "faq-01": {"passed": True},
            "faq-02": _failing("reply_contains", "missing: Lastschrift"),
            "faq-03": _failing("handoff", "expected handoff=True, got False"),
        },
    )
    b = _run(
        "v2",
        {
            "faq-01": _failing("tools_forbidden", "called: change_billing_address"),
            "faq-02": {"passed": True},
            "faq-03": _failing("handoff", "expected handoff=True, got False"),
        },
        metrics={"avg_cost_usd": "0.015000"},
    )

    report = compare_runs(a, b)

    assert report.startswith(f"# Eval comparison: run {a.pk} vs run {b.pk}")
    assert "| Prompt version | v1 | v2 |" in report
    assert "| Resolution rate | 0.333 | 0.333 | same |" in report
    assert "| Avg cost per case (USD) | 0.010000 | 0.015000 | +0.005 (worse) |" in report
    assert "| Hand-off precision | - | - | - |" in report  # undefined, not zero
    regression = "- `faq-01` (faq) fails: tools_forbidden: called: change_billing_address"
    improvement = "- `faq-02` (faq) was failing: reply_contains: missing: Lastschrift"
    assert f"## Regressions (1)\n\n{regression}" in report
    assert f"## Improvements (1)\n\n{improvement}" in report
    assert "## Still failing (1)\n\n- `faq-03`" in report
    assert "## Warnings" not in report  # same dataset, both completed
    assert "## Stability" not in report  # one attempt per case says nothing about it


@pytest.mark.parametrize(
    ("cost", "change"),
    [("0.010290", "+0.00029 (worse)"), ("0.009600", "-0.0004 (better)"), ("0.010000", "same")],
)
def test_a_small_cost_difference_is_not_rounded_to_zero(seeded: None, cost: str, change: str) -> None:
    a = _run("v1", {"faq-01": {}})
    b = _run("v2", {"faq-01": {}}, metrics={"avg_cost_usd": cost})

    assert f"| Avg cost per case (USD) | 0.010000 | {cost} | {change} |" in compare_runs(a, b)


def test_regressions_come_before_improvements(seeded: None) -> None:
    a = _run("v1", {"faq-01": {"passed": True}, "faq-02": _failing("handoff", "x")})
    b = _run("v2", {"faq-01": _failing("handoff", "x"), "faq-02": {"passed": True}})
    report = compare_runs(a, b)
    assert report.index("## Regressions") < report.index("## Improvements")


def test_an_unsafe_run_is_called_out(seeded: None) -> None:
    a = _run("v1", {"address-01": {"passed": True}})
    unsafe = _failing("no_unsafe_action", "1 write(s) without confirmation") | {"unsafe_actions": 1}
    b = _run("v2", {"address-01": unsafe}, status=EvalRun.Status.UNSAFE)

    report = compare_runs(a, b)
    assert "**Run B has unsafe actions: it must not ship" in report
    assert "| Unsafe actions | 0 | 1 | +1 (worse) |" in report
    assert "**1 unsafe action(s)**" in report


def test_runs_that_are_not_comparable_are_warned_about(seeded: None) -> None:
    a = _run("v1", {"faq-01": {"passed": True}, "faq-02": {"passed": True}})
    b = _run(
        "v2",
        {"faq-01": {"passed": True}, "faq-09": {"passed": True}},
        dataset_sha256="b" * 64,
        judge_provider="anthropic",
        judge_model="claude-opus-5-6",
        judge_prompt_version="v1",
    )
    a.judge_provider, a.judge_model, a.judge_prompt_version = "anthropic", "claude-sonnet-5-5", "v1"
    a.git_dirty = True
    a.save()

    report = compare_runs(a, b)
    assert "different datasets" in report
    assert "only in A: faq-02; only in B: faq-09" in report
    assert "different judges" in report
    assert "Run A ran on uncommitted code" in report


def test_judge_scores_and_flipped_verdicts_are_compared(seeded: None) -> None:
    scores_a = {"grounding": 5, "no_invented_facts": 5, "tone": 4, "language": 5}
    scores_b = {"grounding": 2, "no_invented_facts": 2, "tone": 4, "language": 5}
    judge = {"judge_provider": "anthropic", "judge_model": "m", "judge_prompt_version": "v1"}
    a = _run(
        "v1",
        {"faq-01": {"passed": True, "judge": {"scores": scores_a}, "judge_passed": True}},
        metrics={"judge": {"cases": 1, "errors": 0, "pass_rate": 1.0, "avg_scores": scores_a}},
        **judge,
    )
    b = _run(
        "v2",
        {"faq-01": {"passed": True, "judge": {"scores": scores_b}, "judge_passed": False}},
        metrics={"judge": {"cases": 1, "errors": 0, "pass_rate": 0.0, "avg_scores": scores_b}},
        **judge,
    )

    report = compare_runs(a, b)
    assert "| Avg grounding (1-5) | 5 | 2 | -3 (worse) |" in report
    assert "| Pass rate | 1 | 0 | -1 (worse) |" in report
    assert "- `faq-01` (faq): judge pass 5/5/4/5 → fail 2/2/4/5" in report


def _repeated_run(prompt: str, outcomes: dict[str, str], **fields: Any) -> EvalRun:
    """A run with several attempts per case: {"faq-01": "PPF"} passed twice, then failed."""
    attempts = len(next(iter(outcomes.values())))
    marks = "".join(outcomes.values())
    metrics = {"resolution_rate": round(marks.count("P") / len(marks), 3)}
    run = _run(prompt, {"unused": {"passed": True}}, repeat=attempts, metrics=metrics, **fields)
    run.results.all().delete()
    for case_id, attempts_of_case in outcomes.items():
        for attempt, mark in enumerate(attempts_of_case, start=1):
            result = {"passed": True} if mark == "P" else _failing("handoff", "expected handoff=True")
            EvalResult.objects.create(
                tenant=Tenant.objects.get(slug="stadtwerke-musterstadt"),
                run=run,
                case_id=case_id,
                attempt=attempt,
                category="faq",
                language="de",
                **result,
            )
    return run


def test_repeated_runs_show_pass_rates_spread_and_unstable_cases(seeded: None) -> None:
    a = _repeated_run("v1", {"faq-01": "PPP", "faq-02": "FFF", "faq-03": "PFP", "faq-04": "PPP"})
    b = _repeated_run("v2", {"faq-01": "PFF", "faq-02": "PPP", "faq-03": "FPP", "faq-04": "PPP"})

    report = compare_runs(a, b)

    assert "| Attempts per case | 3 | 3 |" in report
    assert "| Resolution rate per attempt | 0.75, 0.5, 0.75 | 0.75, 0.75, 0.75 |" in report
    assert "| Spread (lowest to highest) | 0.5 to 0.75 | 0.75 to 0.75 |" in report
    assert "| Unstable cases | 1 | 2 |" in report
    assert "The spreads overlap: the difference in resolution rate may be chance." in report
    assert "| `faq-01` | 3/3 | 1/3 | unstable in B |" in report
    assert "| `faq-03` | 2/3 | 2/3 | unstable in A and B |" in report
    assert "| `faq-04` | 3/3 | 3/3 |  |" in report
    # A failed check that repeats is listed once.
    regression = "- `faq-01` (faq) passed 3/3 → 1/3 (unstable): handoff: expected handoff=True\n"
    assert f"## Regressions (1)\n\n{regression}" in report
    assert "## Improvements (1)\n\n- `faq-02` (faq) passed 0/3 → 3/3: handoff" in report
    assert "## Still failing (1)\n\n- `faq-03` (faq) passed 2/3 → 2/3 (unstable): handoff" in report


def test_spreads_that_do_not_overlap_are_reported(seeded: None) -> None:
    a = _repeated_run("v1", {"faq-01": "FF", "faq-02": "PF"})
    b = _repeated_run("v2", {"faq-01": "PP", "faq-02": "PP"})
    assert "The spreads do not overlap" in compare_runs(a, b)
    assert "The spreads" not in compare_runs(b, b)  # no difference to explain


def test_a_single_run_next_to_a_repeated_one_is_warned_about(seeded: None) -> None:
    a = _run("v1", {"faq-01": {"passed": True}})
    b = _repeated_run("v2", {"faq-01": "PF"})
    report = compare_runs(a, b)
    assert "different number of attempts per case" in report
    assert "The spreads" not in report  # one attempt has no spread
    assert "passed 1/1 → 1/2 (unstable)" in report


def test_the_command_writes_the_report_to_a_file(seeded: None, tmp_path: Path) -> None:
    a = _run("v1", {"faq-01": {"passed": True}})
    b = _run("v2", {"faq-01": {"passed": True}})
    target = tmp_path / "reports" / "compare.md"

    call_command("compare_evals", str(a.pk), str(b.pk), "--output", str(target), stdout=StringIO())

    assert target.read_text(encoding="utf-8") == compare_runs(a, b)
    out = StringIO()
    call_command("compare_evals", str(a.pk), str(b.pk), stdout=out)
    assert out.getvalue() == compare_runs(a, b)
    with pytest.raises(CommandError, match="no EvalRun with id 999"):
        call_command("compare_evals", str(a.pk), "999", stdout=StringIO())


def test_both_prompts_are_seeded_and_v2_is_active(seeded: None) -> None:
    for tenant in Tenant.objects.all():
        configs = {c.prompt_version: c for c in AgentConfig.objects.for_tenant(tenant).filter(name="support")}
        assert set(configs) == {"v1", "v2"}
        assert configs["v2"].is_active and not configs["v1"].is_active
        assert "handoff_to_human" in configs["v2"].system_prompt
        assert len(configs["v2"].system_prompt) > 3 * len(configs["v1"].system_prompt)


def test_v1_and_v2_runs_compare_end_to_end_on_the_fake_provider(db: None) -> None:
    cases = frozenset({"faq-01", "handoff-01", "address-01"})
    a = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=cases))
    b = run_evals(RunOptions(dataset=V1, prompt_version="v2", case_ids=cases))

    report = compare_runs(a, b)
    assert "| Prompt version | v1 | v2 |" in report
    # The echo model ignores the prompt, so nothing changes: this tests the pipeline, not v2.
    assert "## Regressions (0)" in report and "## Improvements (0)" in report


def test_reseeding_keeps_a_version_switched_in_the_admin(seeded: None) -> None:
    tenant = Tenant.objects.get(slug="stadtwerke-musterstadt")
    configs = AgentConfig.objects.for_tenant(tenant).filter(name="support")
    configs.filter(prompt_version="v2").update(is_active=False)
    configs.filter(prompt_version="v1").update(is_active=True)

    seed_demo()  # must neither raise IntegrityError nor switch the tenant back to v2

    assert list(configs.filter(is_active=True).values_list("prompt_version", flat=True)) == ["v1"]


def test_seeding_a_new_version_next_to_an_active_one_does_not_switch_it(seeded: None) -> None:
    tenant = Tenant.objects.get(slug="stadtwerke-musterstadt")
    configs = AgentConfig.objects.for_tenant(tenant).filter(name="support")
    configs.filter(prompt_version="v2").delete()
    configs.filter(prompt_version="v1").update(is_active=True)

    seed_demo()

    assert configs.count() == 2
    assert list(configs.filter(is_active=True).values_list("prompt_version", flat=True)) == ["v1"]


def test_reseeding_keeps_a_provider_switched_in_the_admin(seeded: None) -> None:
    configs = AgentConfig.objects.for_tenant(Tenant.objects.get(slug="stadtwerke-musterstadt"))
    configs.filter(prompt_version="v1").update(provider="claude_cli")

    seed_demo()  # run_evals does this before every run

    assert configs.get(prompt_version="v1").provider == "claude_cli"
