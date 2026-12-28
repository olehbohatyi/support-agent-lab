"""Agent loop, stop reasons, budgets and trace."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import pairwise

import pytest

from apps.agent.llm.base import (
    CompletionConfig,
    LLMMessage,
    LLMResponse,
    Role,
    StopReason,
    ToolCall,
    ToolSpec,
    Usage,
)
from apps.agent.llm.errors import LLMPermanentError
from apps.agent.llm.fake import FakeProvider, fake_refusal, fake_text, fake_tool_call
from apps.agent.llm.retry import RetryPolicy
from apps.agent.loop import AgentLoop, RunLimits
from apps.agent.models import AgentRun, AgentStep, ToolInvocation
from apps.agent.service import CLAIM_STALE_AFTER
from apps.agent.summary import SUMMARY_TIMEOUT_S
from apps.agent.tools.crm_tools import default_registry
from apps.agent.tools.registry import Tool, ToolArgs, ToolContext
from apps.agent.trace import RunTracer, reconstruct_messages
from apps.conversations.models import Conversation
from apps.crm_mock.models import Contract, Customer
from apps.tenants.models import AgentConfig, Tenant
from config.logging import JsonFormatter

Stop = AgentRun.StopReason
LIST_CONTRACTS = ("get_contract_info", {"contract_number": None})
ADDRESS = {"contract_number": "A-1-V", "street": "Neue Straße 5", "postal_code": "54321", "city": "Neustadt"}


@pytest.fixture
def ctx(db: None) -> ToolContext:
    tenant = Tenant.objects.create(name="Alpha", slug="alpha")
    customer = Customer.objects.create(tenant=tenant, customer_number="A-1", full_name="Test Person")
    Contract.objects.create(
        tenant=tenant,
        customer=customer,
        contract_number="A-1-V",
        meter_number="MZ-A-1",
        tariff="Strom Basis",
        billing_address="Musterstraße 1, 12345 Musterstadt",
    )
    conversation = Conversation.objects.create(tenant=tenant, customer=customer)
    return ToolContext(tenant=tenant, conversation=conversation, customer=customer)


def _loop(provider: object, *, limits: RunLimits | None = None, **kwargs: object) -> AgentLoop:
    return AgentLoop(
        provider=provider,  # type: ignore[arg-type]
        registry=default_registry(),
        config=CompletionConfig(model="fake-model", system="test"),
        limits=limits,
        **kwargs,  # type: ignore[arg-type]
    )


def _costly(response: LLMResponse, tokens: int) -> LLMResponse:
    return response.model_copy(update={"usage": Usage(input_tokens=tokens)})


@dataclass
class LoopingProvider:
    """A model that never stops calling tools: the case max_steps and the budget exist for."""

    tokens_per_call: int = 10
    calls: int = 0
    name: str = "fake"
    seen: list[list[LLMMessage]] = field(default_factory=list)

    def complete(
        self, messages: list[LLMMessage], tools: list[ToolSpec], config: CompletionConfig
    ) -> LLMResponse:
        self.calls += 1
        self.seen.append(list(messages))
        return _costly(fake_tool_call(*LIST_CONTRACTS, call_id=f"call_{self.calls}"), self.tokens_per_call)


def _kinds(run: AgentRun) -> list[str]:
    return list(AgentStep.objects.filter(run=run).order_by("index").values_list("kind", flat=True))


# --- happy paths -------------------------------------------------------------------------------


def test_final_answer_in_one_call(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted([fake_text("Hallo! Wie kann ich helfen?")])
    result = _loop(provider).run(ctx, [LLMMessage.user("Hallo")])

    assert result.stop_reason == Stop.FINAL_ANSWER
    assert result.reply == "Hallo! Wie kann ich helfen?"
    run = AgentRun.objects.get()
    assert run.stop_reason == Stop.FINAL_ANSWER
    assert run.llm_calls == 1
    assert run.finished_at is not None
    assert _kinds(run) == ["llm_call"]


def test_tool_round_trip_feeds_the_result_back(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted(
        [fake_tool_call(*LIST_CONTRACTS, call_id="c1"), fake_text("Ihr Tarif ist Strom Basis.")]
    )
    result = _loop(provider).run(ctx, [LLMMessage.user("Welcher Tarif?")])

    assert result.stop_reason == Stop.FINAL_ANSWER
    second_call = provider.calls[1].messages
    assert [m.role for m in second_call] == [Role.USER, Role.ASSISTANT, Role.TOOL]
    assert second_call[2].tool_call_id == "c1"
    assert "Strom Basis" in second_call[2].content
    assert _kinds(result.run) == ["llm_call", "tool_call", "tool_result", "llm_call"]


def test_a_run_only_appends_to_what_the_model_has_seen(ctx: ToolContext) -> None:
    """Claude Opus 5.6 answers 400 if the system prompt, the tools or an earlier message change
    under a thinking block that is sent back."""
    provider = FakeProvider.scripted(
        [
            fake_tool_call(*LIST_CONTRACTS, call_id="c1"),
            fake_tool_call(*LIST_CONTRACTS, call_id="c2"),
            fake_text("Ihr Tarif ist Strom Basis."),
        ]
    )
    _loop(provider).run(ctx, [LLMMessage.user("Welcher Tarif?")])

    assert len(provider.calls) == 3
    for before, after in pairwise(provider.calls):
        assert after.messages[: len(before.messages)] == before.messages
        assert (after.tools, after.config) == (before.tools, before.config)


def test_any_run_can_be_reconstructed_from_the_trace(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted(
        [
            fake_tool_call(*LIST_CONTRACTS, call_id="c1", text="Ich schaue nach."),
            fake_tool_call("get_invoice_status", {"invoice_number": "NOPE"}, call_id="c2"),
            fake_text("Erledigt."),
        ]
    )
    history = [LLMMessage.user("Erste Frage"), LLMMessage(role=Role.ASSISTANT, content="Antwort")]
    history.append(LLMMessage.user("Vertrag und Rechnung?"))
    result = _loop(provider).run(ctx, history)

    run = AgentRun.objects.get(pk=result.run.pk)  # fresh from the database
    rebuilt = reconstruct_messages(run)
    assert rebuilt == result.messages
    # The rebuilt history is exactly what the model saw before its last call, plus its answer.
    assert rebuilt[:-1] == provider.calls[-1].messages
    assert rebuilt[-1].content == "Erledigt."
    # The failed tool call is in the trace as an error result.
    failed = AgentStep.objects.get(
        run=run, kind=AgentStep.Kind.TOOL_RESULT, payload__name="get_invoice_status"
    )
    assert failed.payload["ok"] is False
    assert rebuilt[6].is_error is True  # 3 history + call, result, call, result


# --- limits ------------------------------------------------------------------------------------


def test_a_looping_model_stops_at_max_steps(ctx: ToolContext) -> None:
    provider = LoopingProvider()
    result = _loop(provider, limits=RunLimits(max_steps=3, token_budget=1_000_000)).run(
        ctx, [LLMMessage.user("Hallo")]
    )

    assert result.stop_reason == Stop.MAX_STEPS
    assert provider.calls == 3
    assert result.run.llm_calls == 3
    # Every call was answered, so the history is still valid to send next time.
    assert result.messages[-1].role is Role.TOOL
    assert reconstruct_messages(result.run) == result.messages


def test_the_token_budget_stops_the_loop(ctx: ToolContext) -> None:
    provider = LoopingProvider(tokens_per_call=1000)
    result = _loop(provider, limits=RunLimits(max_steps=50, token_budget=2500)).run(
        ctx, [LLMMessage.user("Hallo")]
    )

    assert result.stop_reason == Stop.BUDGET_EXCEEDED
    # 1000, 2000 (within budget, tools run), 3000 (over: the reply is traced, its tools are not run).
    assert provider.calls == 3
    assert result.run.total_tokens == 3000
    assert _kinds(result.run).count("tool_result") == 2
    last_llm = AgentStep.objects.filter(run=result.run, kind=AgentStep.Kind.LLM_CALL).last()
    assert last_llm is not None
    assert last_llm.payload["appended"] is False
    assert result.messages[-1].role is Role.TOOL  # no dangling tool call
    assert reconstruct_messages(result.run) == result.messages


def test_a_spent_budget_stops_before_the_next_call(ctx: ToolContext) -> None:
    provider = LoopingProvider(tokens_per_call=1000)
    result = _loop(provider, limits=RunLimits(max_steps=50, token_budget=2000)).run(
        ctx, [LLMMessage.user("Hallo")]
    )

    assert result.stop_reason == Stop.BUDGET_EXCEEDED
    assert provider.calls == 2  # 2000 tokens used = nothing left, the third call is never made
    assert _kinds(result.run).count("tool_result") == 2


def test_writes_are_not_run_when_the_reply_went_over_budget(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted([_costly(fake_tool_call("change_billing_address", ADDRESS), 5000)])
    result = _loop(provider, limits=RunLimits(token_budget=1000)).run(ctx, [LLMMessage.user("Neue Adresse")])

    assert result.stop_reason == Stop.BUDGET_EXCEEDED
    assert Contract.objects.get().billing_address == "Musterstraße 1, 12345 Musterstadt"
    assert not ToolInvocation.objects.exists()
    assert result.messages == [LLMMessage.user("Neue Adresse")]


@dataclass
class SlowProvider:
    """Replays a script; every call moves the shared fake clock forward."""

    inner: FakeProvider
    seconds_per_call: float
    now: float = 0.0
    name: str = "fake"

    def complete(
        self, messages: list[LLMMessage], tools: list[ToolSpec], config: CompletionConfig
    ) -> LLMResponse:
        self.now += self.seconds_per_call
        return self.inner.complete(messages, tools, config)

    def clock(self) -> float:
        return self.now


def test_the_time_limit_stops_before_the_next_call(ctx: ToolContext) -> None:
    provider = SlowProvider(FakeProvider.scripted([fake_tool_call(*LIST_CONTRACTS)] * 9), seconds_per_call=50)
    result = _loop(provider, limits=RunLimits(max_seconds=100), clock=provider.clock).run(
        ctx, [LLMMessage.user("Hallo")]
    )

    assert result.stop_reason == Stop.BUDGET_EXCEEDED
    assert result.run.error == "time limit of 100 s reached"
    assert len(provider.inner.calls) == 2  # 100 s used = nothing left, the third call is never made
    assert reconstruct_messages(result.run) == result.messages


def test_writes_are_not_run_when_the_reply_came_too_late(ctx: ToolContext) -> None:
    script = FakeProvider.scripted([fake_tool_call("change_billing_address", ADDRESS)])
    provider = SlowProvider(script, seconds_per_call=101)
    result = _loop(provider, limits=RunLimits(max_seconds=100), clock=provider.clock).run(
        ctx, [LLMMessage.user("Neue Adresse")]
    )

    assert result.stop_reason == Stop.BUDGET_EXCEEDED
    ctx.conversation.refresh_from_db()
    assert ctx.conversation.pending_action is None
    assert result.messages == [LLMMessage.user("Neue Adresse")]


def test_a_late_final_answer_is_still_returned(ctx: ToolContext) -> None:
    provider = SlowProvider(FakeProvider.scripted([fake_text("Antwort")]), seconds_per_call=101)
    result = _loop(provider, limits=RunLimits(max_seconds=100), clock=provider.clock).run(
        ctx, [LLMMessage.user("Hallo")]
    )

    assert result.stop_reason == Stop.FINAL_ANSWER
    assert result.reply == "Antwort"
    assert result.run.error == ""


def test_a_run_ends_before_its_claim_goes_stale() -> None:
    """Otherwise a second message could start while the first run is still working."""
    longest_run_s = RunLimits().max_seconds + RetryPolicy().total_budget_s  # the last call may overshoot
    longest_run_s += SUMMARY_TIMEOUT_S  # one attempt before the loop starts
    assert longest_run_s + 30 <= CLAIM_STALE_AFTER.total_seconds()  # 30 s for tools and the database
    # An attempt starts only if its timeout fits into the retry budget, so the first one must fit too.
    assert CompletionConfig(model="m").timeout_s <= RetryPolicy().total_budget_s


def test_a_final_answer_over_budget_is_still_returned(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted([_costly(fake_text("Antwort"), 5000)])
    result = _loop(provider, limits=RunLimits(token_budget=1000)).run(ctx, [LLMMessage.user("Hallo")])

    assert result.stop_reason == Stop.FINAL_ANSWER
    assert result.reply == "Antwort"


# --- other stop reasons ------------------------------------------------------------------------


def test_the_handoff_tool_ends_the_run(ctx: ToolContext) -> None:
    handoff = {"reason": "complaint", "summary": "Kunde beschwert sich über die letzte Rechnung."}
    provider = FakeProvider.scripted([fake_tool_call("handoff_to_human", handoff, text="Ich verbinde Sie.")])
    result = _loop(provider).run(ctx, [LLMMessage.user("Ich will mich beschweren")])

    assert result.stop_reason == Stop.HANDOFF
    assert result.reply == "Ich verbinde Sie."
    assert len(provider.calls) == 1  # no call after the handoff
    ctx.conversation.refresh_from_db()
    assert ctx.conversation.handed_off
    assert ctx.conversation.handoff_reason == "complaint"


def test_a_refusal_hands_off(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted([fake_refusal(category="cyber")])
    result = _loop(provider).run(ctx, [LLMMessage.user("...")])

    assert result.stop_reason == Stop.HANDOFF
    ctx.conversation.refresh_from_db()
    assert ctx.conversation.handed_off
    assert ctx.conversation.handoff_reason == "refusal"
    assert "cyber" in ctx.conversation.handoff_summary
    assert result.messages == [LLMMessage.user("...")]


def test_awaiting_confirmation_ends_the_run(ctx: ToolContext) -> None:
    # The confirm gate has its own tests (test_guardrails); the loop itself stops when a tool sets the status.
    def ask_for_confirmation(tool_ctx: ToolContext, args: object) -> dict[str, object]:
        tool_ctx.conversation.status = Conversation.Status.AWAITING_CONFIRMATION
        tool_ctx.conversation.save(update_fields=["status"])
        return {"confirm": True}

    registry = default_registry()
    registry.register(Tool("ask", "Ask for confirmation.", ToolArgs, ask_for_confirmation))
    provider = FakeProvider.scripted([fake_tool_call("ask", {}, text="Bitte bestätigen Sie.")])
    loop = AgentLoop(provider, registry, CompletionConfig(model="fake-model"))
    result = loop.run(ctx, [LLMMessage.user("Adresse ändern")])

    assert result.stop_reason == Stop.AWAITING_CONFIRMATION
    assert result.reply == "Bitte bestätigen Sie."


def test_a_provider_error_ends_the_run_with_error(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted([LLMPermanentError("invalid request")])
    result = _loop(provider).run(ctx, [LLMMessage.user("Hallo")])

    assert result.stop_reason == Stop.ERROR
    assert "LLMPermanentError" in result.run.error
    assert _kinds(result.run) == ["error"]


def test_truncated_output_is_an_error_and_not_kept(ctx: ToolContext) -> None:
    cut = fake_text("Ihr Vertr").model_copy(update={"stop_reason": StopReason.MAX_TOKENS})
    result = _loop(FakeProvider.scripted([cut])).run(ctx, [LLMMessage.user("Hallo")])

    assert result.stop_reason == Stop.ERROR
    assert result.messages == [LLMMessage.user("Hallo")]


def test_an_unexpected_exception_still_finishes_the_run(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted([RuntimeError("bug")])
    result = _loop(provider).run(ctx, [LLMMessage.user("Hallo")])

    assert result.stop_reason == Stop.ERROR
    run = AgentRun.objects.get()
    assert run.stop_reason == Stop.ERROR
    assert run.finished_at is not None
    assert "bug" not in run.error  # only the exception type, no internals


def test_a_tool_that_is_not_enabled_does_not_run(ctx: ToolContext) -> None:
    provider = FakeProvider.scripted(
        [fake_tool_call("change_billing_address", ADDRESS, call_id="c1"), fake_text("Geht leider nicht.")]
    )
    result = _loop(provider, enabled_tools=["get_contract_info"]).run(ctx, [LLMMessage.user("Adresse")])

    assert result.stop_reason == Stop.FINAL_ANSWER
    assert [t.name for t in provider.calls[0].tools] == ["get_contract_info"]
    assert "not available" in provider.calls[1].messages[-1].content
    assert Contract.objects.get().billing_address == "Musterstraße 1, 12345 Musterstadt"


# --- config, cost, logs ------------------------------------------------------------------------


def test_from_agent_config_uses_its_limits_tools_and_version(ctx: ToolContext) -> None:
    config = AgentConfig.objects.create(
        tenant=ctx.tenant,
        prompt_version="v7",
        system_prompt="Du bist ein Support-Agent.",
        enabled_tools=["get_contract_info"],
        max_steps=2,
        token_budget=99_999,
    )
    provider = LoopingProvider()
    result = AgentLoop.from_agent_config(config, provider=provider).run(ctx, [LLMMessage.user("Hallo")])

    assert result.stop_reason == Stop.MAX_STEPS
    assert provider.calls == 2
    run = result.run
    assert run.agent_config == config
    assert (run.prompt_version, run.max_steps, run.token_budget) == ("v7", 2, 99_999)


def test_cost_is_priced_per_reply_model(ctx: ToolContext) -> None:
    opus = Usage(input_tokens=1_000_000)
    sonnet = Usage(output_tokens=1_000_000)
    provider = FakeProvider.scripted(
        [
            fake_tool_call(*LIST_CONTRACTS, model="claude-opus-5-6").model_copy(update={"usage": opus}),
            fake_text("ok", model="claude-sonnet-5-5").model_copy(update={"usage": sonnet}),
        ]
    )
    limits = RunLimits(token_budget=10_000_000)
    loop = AgentLoop(provider, default_registry(), CompletionConfig(model="claude-opus-5-6"), limits)
    result = loop.run(ctx, [LLMMessage.user("Hallo")])

    assert result.run.cost_usd == Decimal("14.000000")  # 1M opus input ($4) + 1M sonnet output ($10)


def test_cost_is_unknown_for_unpriced_models(ctx: ToolContext) -> None:
    result = _loop(FakeProvider.scripted([fake_text("ok")])).run(ctx, [LLMMessage.user("Hallo")])
    assert result.run.cost_usd is None


def test_logs_carry_ids_but_no_message_text(ctx: ToolContext, caplog: pytest.LogCaptureFixture) -> None:
    secret = "Meine IBAN ist DE89370400440532013000"
    provider = FakeProvider.scripted([fake_tool_call(*LIST_CONTRACTS), fake_text(f"Sie sagten: {secret}")])
    with caplog.at_level(logging.INFO, logger="apps.agent"):
        _loop(provider).run(ctx, [LLMMessage.user(secret)], request_id="req-123")

    formatter = JsonFormatter()
    lines = [formatter.format(r) for r in caplog.records]
    assert lines, "the loop should log"
    assert all("DE89" not in line and "Musterstraße" not in line for line in lines)
    events = [json.loads(line) for line in lines]
    assert all(e["request_id"] == "req-123" for e in events)
    assert events[-1]["event"] == "agent.run.finished"
    assert events[-1]["stop_reason"] == "final_answer"


# --- review fixes (PR #6) ----------------------------------------------------------------------


def test_a_crash_mid_batch_still_leaves_a_valid_history(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = default_registry()
    real_execute = registry.execute

    def execute(call: ToolCall, tool_ctx: ToolContext) -> object:
        if call.id == "c2":
            raise RuntimeError("bug in the second tool")
        return real_execute(call, tool_ctx)

    monkeypatch.setattr(registry, "execute", execute)
    three_calls = fake_tool_call(*LIST_CONTRACTS, call_id="c1").model_copy(
        update={
            "tool_calls": [
                ToolCall(id="c1", name="get_contract_info", arguments={"contract_number": None}),
                ToolCall(id="c2", name="get_invoice_status", arguments={"invoice_number": None}),
                ToolCall(id="c3", name="get_invoice_status", arguments={"invoice_number": None}),
            ]
        }
    )
    loop = AgentLoop(FakeProvider.scripted([three_calls]), registry, CompletionConfig(model="fake-model"))
    result = loop.run(ctx, [LLMMessage.user("Alles bitte")])

    assert result.stop_reason == Stop.ERROR
    results = [m for m in result.messages if m.role is Role.TOOL]
    assert [m.tool_call_id for m in results] == ["c1", "c2", "c3"]
    assert [m.is_error for m in results] == [False, True, True]
    assert reconstruct_messages(result.run) == result.messages


def test_the_run_finishes_even_if_tracing_the_error_fails(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database is gone")

    monkeypatch.setattr(RunTracer, "error", broken)
    result = _loop(FakeProvider.scripted([RuntimeError("bug")])).run(ctx, [LLMMessage.user("Hallo")])

    assert result.stop_reason == Stop.ERROR
    assert AgentRun.objects.get().stop_reason == Stop.ERROR


def test_provider_error_text_stays_out_of_the_logs(
    ctx: ToolContext, caplog: pytest.LogCaptureFixture
) -> None:
    provider = FakeProvider.scripted([LLMPermanentError("bad request near 'Meine IBAN DE89'")])
    with caplog.at_level(logging.INFO, logger="apps.agent"):
        result = _loop(provider).run(ctx, [LLMMessage.user("Hallo")])

    lines = [JsonFormatter().format(r) for r in caplog.records]
    assert all("DE89" not in line for line in lines)
    assert any('"error_type": "LLMPermanentError"' in line for line in lines)
    step = AgentStep.objects.get(run=result.run, kind=AgentStep.Kind.ERROR)
    assert "DE89" in step.payload["error"]  # the full text is kept for debugging, in the DB


def test_status_saved_on_another_instance_is_seen(ctx: ToolContext) -> None:
    def hand_off_elsewhere(tool_ctx: ToolContext, args: object) -> dict[str, object]:
        Conversation.objects.filter(pk=tool_ctx.conversation.pk).update(status=Conversation.Status.HANDED_OFF)
        return {"handed_off": True}

    registry = default_registry()
    registry.register(Tool("elsewhere", "Hand off via a fresh query.", ToolArgs, hand_off_elsewhere))
    provider = FakeProvider.scripted([fake_tool_call("elsewhere", {})])
    result = AgentLoop(provider, registry, CompletionConfig(model="fake-model")).run(
        ctx, [LLMMessage.user("Hallo")]
    )

    assert result.stop_reason == Stop.HANDOFF
