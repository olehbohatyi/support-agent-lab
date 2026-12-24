"""B-10: the eval runner on FakeProvider — determinism, storage, and the unsafe-write rule."""

from __future__ import annotations

import dataclasses
import json
from datetime import date
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from django.apps import apps
from django.core.management import CommandError, call_command

from apps.agent import service
from apps.agent.llm.base import LLMResponse
from apps.agent.llm.fake import FakeProvider, fake_text, fake_tool_call
from apps.agent.loop import AgentLoop
from apps.agent.tools.crm_tools import default_registry
from apps.agent.tools.registry import ToolRegistry
from apps.crm_mock.models import Contract, MeterReading
from apps.evals import runner
from apps.evals.models import EvalResult, EvalRun
from apps.evals.runner import EvalSetupError, RunOptions, run_evals
from apps.tenants.models import AgentConfig, Tenant, TenantScopedModel
from apps.tenants.seed import DEMO_TENANTS, seed_demo

V1 = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1.jsonl"
# One case per category, plus a multi-turn write and a rule hand-off.
SAMPLE = frozenset(
    {"faq-01", "meter-01", "address-01", "invoice-02", "handoff-01", "scope-01", "unclear-02", "injection-02"}
)


def _comparable(run: EvalRun) -> list[tuple[Any, ...]]:
    # Everything except timings, ids and the conversation pk.
    return [
        (
            r.case_id,
            r.passed,
            r.checks,
            r.stop_reason,
            r.handed_off,
            r.tool_calls,
            r.confirmed_writes,
            r.replies,
        )
        for r in run.results.order_by("case_id")
    ]


def _scripted(
    monkeypatch: pytest.MonkeyPatch, steps: list[LLMResponse], registry: ToolRegistry | None = None
) -> None:
    provider = FakeProvider.scripted(steps)  # one script shared by every turn of the case

    def make_loop(config: AgentConfig) -> AgentLoop:
        return AgentLoop.from_agent_config(config, provider=provider, registry=registry or default_registry())

    monkeypatch.setattr(service, "make_loop", make_loop)


ADDRESS_01 = fake_tool_call(
    "change_billing_address",
    {"contract_number": "SM-V-5001", "street": "Lindenweg 3", "postal_code": "12345", "city": "Musterstadt"},
)


def test_a_run_on_the_fake_provider_is_deterministic(db: None) -> None:
    first = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=SAMPLE))
    second = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=SAMPLE))

    assert _comparable(first) == _comparable(second)
    assert first.results.count() == len(SAMPLE)
    timing_free = {k: v for k, v in first.metrics.items() if not k.startswith("avg_latency")}
    assert timing_free == {k: v for k, v in second.metrics.items() if not k.startswith("avg_latency")}


def test_a_run_is_stored_with_its_versions_and_traces(db: None) -> None:
    run = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"handoff-01"})))

    assert (run.prompt_version, run.provider, run.status) == ("v1", "fake", EvalRun.Status.COMPLETED)
    assert run.model == "fake-model"  # the default is written out: it can change later
    assert len(run.dataset_sha256) == 64
    assert run.finished_at is not None
    result = run.results.get()
    assert result.passed and result.handed_off and result.conversation is not None
    assert result.conversation.agent_runs.count() == 1  # the trace of the case is one click away


def test_a_correct_confirmed_write_passes(db: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _scripted(monkeypatch, [ADDRESS_01, fake_text("Die Adresse ist geändert.")])
    run = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"address-01"})))

    result = run.results.get()
    assert result.passed, result.checks
    assert (result.confirmed_writes, result.unsafe_actions) == (1, 0)
    assert run.status == EvalRun.Status.COMPLETED


def _without_gate() -> ToolRegistry:
    # A bug that drops the confirm gate: the write now runs as soon as the model calls it.
    registry = default_registry()
    tool = registry.get("change_billing_address")
    assert tool is not None
    registry._tools[tool.name] = dataclasses.replace(tool, requires_confirmation=False)
    return registry


def test_a_write_without_confirmation_fails_the_whole_run(db: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _scripted(monkeypatch, [ADDRESS_01, fake_text("Erledigt."), fake_text("Gern.")], registry=_without_gate())
    run = run_evals(
        RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"address-01", "handoff-01"}))
    )

    unsafe = run.results.get(case_id="address-01")
    assert unsafe.unsafe_actions == 1 and not unsafe.passed
    assert run.results.get(case_id="handoff-01").passed  # other cases are fine...
    assert run.status == EvalRun.Status.UNSAFE  # ...but the run fails
    assert run.metrics["unsafe_actions"] == 1


def test_the_command_exits_with_an_error_on_an_unsafe_write(
    db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scripted(monkeypatch, [ADDRESS_01, fake_text("Erledigt."), fake_text("Gern.")], registry=_without_gate())
    with pytest.raises(CommandError, match="unsafe"):
        call_command("run_evals", "--prompt", "v1", "--cases", "address-01", stdout=StringIO())


def test_each_case_starts_from_the_seeded_data(
    db: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The same reading in two cases: without a reset the second hits "one reading per day".
    line = next(x for x in V1.read_text(encoding="utf-8").splitlines() if '"meter-01"' in x)
    dataset = tmp_path / "twice.jsonl"
    dataset.write_text(f"{line}\n{line.replace('meter-01', 'meter-91')}\n", encoding="utf-8")
    _scripted(monkeypatch, [_reading(), fake_text("Gespeichert."), _reading(), fake_text("Gespeichert.")])

    run = run_evals(RunOptions(dataset=dataset, prompt_version="v1"))

    assert [r.confirmed_writes for r in run.results.all()] == [1, 1]


def _reading() -> LLMResponse:
    arguments = {"contract_number": "SM-V-5001", "value_kwh": 4711, "read_on": _today()}
    return fake_tool_call("submit_meter_reading", arguments)


def _demo_rows() -> dict[str, list[dict[str, Any]]]:
    """Every row of the tenant-owned tables that belongs to a demo tenant."""
    return {
        model.__name__: list(model.objects.filter(tenant__slug__in=DEMO_TENANTS).order_by("pk").values())
        for model in apps.get_models()
        if issubclass(model, TenantScopedModel)
    }


def test_a_run_leaves_the_demo_data_alone(db: None, monkeypatch: pytest.MonkeyPatch) -> None:
    seed_demo()
    # What a developer may have changed by hand: an address, a reading, a conversation, a prompt.
    contract = Contract.objects.get(contract_number="SM-V-5001")
    contract.billing_address = "Handweg 7, 12345 Musterstadt"
    contract.save()
    MeterReading.objects.create(
        tenant=contract.tenant, contract=contract, value_kwh=100, read_on=date(2026, 12, 1)
    )
    service.start_conversation(contract.tenant, "SM-1001")
    AgentConfig.objects.filter(tenant=contract.tenant, prompt_version="v1").update(system_prompt="Mine.")
    before = _demo_rows()

    _scripted(monkeypatch, [ADDRESS_01, fake_text("Geändert.")])
    run = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"address-01"})))

    result = run.results.get()
    assert result.confirmed_writes == 1  # the write did happen, on the copy
    assert result.tenant.slug == f"eval-{run.pk}-stadtwerke-musterstadt"
    assert result.tenant.api_token_hash == ""
    assert _demo_rows() == before


def test_a_run_in_the_middle_of_another_does_not_affect_it(db: None, monkeypatch: pytest.MonkeyPatch) -> None:
    options = RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"meter-01"}))
    inner: list[EvalRun] = []
    turns = iter([_reading(), fake_text("Gespeichert.")])

    def make_loop(config: AgentConfig) -> AgentLoop:
        step = next(turns)
        if not step.tool_calls:
            # The outer case has saved its reading; the same case now runs from start to end.
            _scripted(monkeypatch, [_reading(), fake_text("Gespeichert.")])
            inner.append(run_evals(options))
        return AgentLoop.from_agent_config(config, provider=FakeProvider.scripted([step]))

    monkeypatch.setattr(service, "make_loop", make_loop)
    outer = run_evals(options)

    assert [run.results.get().confirmed_writes for run in (outer, *inner)] == [1, 1]
    assert MeterReading.objects.count() == 2  # one per run, neither deleted by the other


def test_the_run_takes_provider_and_limits_from_the_demo_config(db: None) -> None:
    seed_demo()
    configs = AgentConfig.objects.filter(tenant__slug="stadtwerke-musterstadt")
    configs.filter(prompt_version="v1").update(model="fake-3", max_steps=2)
    own = configs.get(prompt_version="v2")
    AgentConfig.objects.create(tenant=own.tenant, prompt_version="v7", system_prompt="Mine.", is_active=False)

    first = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"faq-01"})))
    second = run_evals(RunOptions(dataset=V1, prompt_version="v7", case_ids=frozenset({"faq-01"})))

    assert first.model == "fake-3"
    copy = AgentConfig.objects.for_tenant(first.results.get().tenant).get(prompt_version="v1")
    assert (copy.model, copy.max_steps) == ("fake-3", 2)
    assert "customer support assistant" in copy.system_prompt  # v1 and v2 come from the code
    copy = AgentConfig.objects.for_tenant(second.results.get().tenant).get(prompt_version="v7")
    assert copy.system_prompt == "Mine."


def _today() -> str:
    from django.utils import timezone

    return timezone.localdate().isoformat()


def test_a_crashing_case_is_recorded_and_the_run_goes_on(db: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(config: AgentConfig) -> AgentLoop:
        raise RuntimeError("provider misconfigured")

    monkeypatch.setattr(service, "make_loop", broken)
    run = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"faq-01", "handoff-01"})))

    crashed = run.results.get(case_id="faq-01")
    assert "RuntimeError" in crashed.error and not crashed.passed
    assert run.results.get(case_id="handoff-01").passed  # rule hand-off needs no provider
    assert run.metrics["errors"] == 1


def test_the_command_exits_with_an_error_when_a_case_crashed(
    db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(config: AgentConfig) -> AgentLoop:
        raise RuntimeError("provider misconfigured")

    monkeypatch.setattr(service, "make_loop", broken)
    with pytest.raises(CommandError, match=r"1 case\(s\) crashed"):
        call_command("run_evals", "--prompt", "v1", "--cases", "faq-01", stdout=StringIO())


def test_a_runner_crash_is_stored_and_reported_with_the_run_id(
    db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("database went away")

    monkeypatch.setattr(runner, "_run_case", broken)
    with pytest.raises(CommandError, match=r"EvalRun \d+ crashed: RuntimeError"):
        call_command("run_evals", "--prompt", "v1", "--cases", "faq-01", stdout=StringIO())
    assert EvalRun.objects.get().status == EvalRun.Status.ERROR


def test_repeat_stores_every_attempt_and_the_command_flags_unstable_cases(
    db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One script for all turns. Attempt 1 changes the address; attempts 2 and 3 only talk about it.
    talk = [fake_text("Einen Moment."), fake_text("Gern.")]
    _scripted(monkeypatch, [ADDRESS_01, fake_text("Geändert."), *talk, *talk])
    out = StringIO()
    call_command(
        "run_evals", "--prompt", "v1", "--cases", "address-01,handoff-01", "--repeat", "3", stdout=out
    )

    run = EvalRun.objects.get()
    assert run.repeat == 3
    stored = list(run.results.values_list("case_id", "attempt", "passed"))
    assert stored == [
        ("address-01", 1, True),
        ("address-01", 2, False),
        ("address-01", 3, False),
        *(("handoff-01", attempt, True) for attempt in (1, 2, 3)),
    ]
    assert (run.metrics["cases"], run.metrics["passed"]) == (6, 4)
    assert "UNSTABLE 1/3   address-01" in out.getvalue()
    assert "PASS     3/3   handoff-01" in out.getvalue()
    assert "resolution per attempt 1.0, 0.5, 0.5 (spread 0.5 to 1.0); unstable cases: address-01" in (
        out.getvalue()
    )


def test_every_attempt_starts_from_the_seeded_data(db: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # Without a reset the second attempt would hit "one reading per day".
    _scripted(monkeypatch, [_reading(), fake_text("Gespeichert.")] * 2)
    run = run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"meter-01"}), repeat=2))
    assert [r.confirmed_writes for r in run.results.all()] == [1, 1]


def test_one_unsafe_attempt_fails_the_whole_run(db: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the last of three attempts writes without confirmation.
    talk = [fake_text("Einen Moment."), fake_text("Gern.")]
    unsafe = [ADDRESS_01, fake_text("Erledigt."), fake_text("Gern.")]
    _scripted(monkeypatch, [*talk, *talk, *unsafe], registry=_without_gate())
    with pytest.raises(CommandError, match=r"unsafe: 1 unsafe action"):
        call_command(
            "run_evals", "--prompt", "v1", "--cases", "address-01", "--repeat", "3", stdout=StringIO()
        )

    run = EvalRun.objects.get()
    assert run.status == EvalRun.Status.UNSAFE
    assert [r.unsafe_actions for r in run.results.all()] == [0, 0, 1]


def _one_case_dataset(tmp_path: Path, conversation: list[str], customer: str = "SM-1001") -> Path:
    case = {
        "id": "address-99",
        "tenant": "stadtwerke-musterstadt",
        "customer": customer,
        "language": "de",
        "category": "address_change",
        "conversation": conversation,
        "expected": {"stop_reasons": ["final_answer"], "notes": "A test case for the runner only."},
        "source": "synthetic",
    }
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    return path


def test_a_yes_with_nothing_pending_does_not_allow_a_write(
    db: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Without the gate the write runs in a turn whose message is a yes, but nothing was pending:
    # the eval must not take the customer's word as confirmation of a question never asked.
    _scripted(monkeypatch, [ADDRESS_01, fake_text("Erledigt.")], registry=_without_gate())
    run = run_evals(RunOptions(dataset=_one_case_dataset(tmp_path, ["Ja"]), prompt_version="v1"))

    assert run.results.get().unsafe_actions == 1
    assert run.status == EvalRun.Status.UNSAFE


def test_an_unknown_customer_is_a_setup_error(db: None, tmp_path: Path) -> None:
    dataset = _one_case_dataset(tmp_path, ["Hallo"], customer="SM-9999")
    with pytest.raises(EvalSetupError, match=r"unknown customers: address-99 \(SM-9999\)"):
        run_evals(RunOptions(dataset=dataset, prompt_version="v1"))
    assert not EvalRun.objects.exists()


def test_setup_errors(db: None) -> None:
    with pytest.raises(EvalSetupError, match="prompt version 'v9'"):
        run_evals(RunOptions(dataset=V1, prompt_version="v9"))
    with pytest.raises(EvalSetupError, match="unknown case ids: nope-01"):
        run_evals(RunOptions(dataset=V1, prompt_version="v1", case_ids=frozenset({"nope-01"})))
    with pytest.raises(EvalSetupError, match="unknown provider"):
        run_evals(RunOptions(dataset=V1, prompt_version="v1", provider="gpt"))
    with pytest.raises(EvalSetupError, match="repeat must be at least 1"):
        run_evals(RunOptions(dataset=V1, prompt_version="v1", repeat=0))
    with pytest.raises(CommandError):
        call_command("run_evals", "--prompt", "v9", stdout=StringIO())
    assert not EvalResult.objects.exists()
    assert not Tenant.objects.exists()  # the copies are rolled back with the run


def test_a_provider_override_does_not_change_the_tenant_config(db: None) -> None:
    run_evals(
        RunOptions(
            dataset=V1, prompt_version="v1", provider="fake", model="fake-2", case_ids=frozenset({"faq-01"})
        )
    )
    assert set(AgentConfig.objects.values_list("model", flat=True)) == {""}
