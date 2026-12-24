"""The agent loop, written by hand (ADR-007, ADR-016): model call → tools → results back → repeat.

One ``AgentLoop.run`` handles one customer message. It always ends with exactly one stop reason:

- final_answer           the model answered without asking for tools;
- handoff                the handoff tool ran, or the model refused (a person takes over);
- awaiting_confirmation  a write tool is waiting for the customer's "yes" (the confirm gate, ADR-010);
- max_steps              the model asked for tools ``max_steps`` times in a row;
- budget_exceeded        the run spent its token budget or its time (``run.error`` says so for time);
- error                  the provider failed after retries, cut its output off, or the loop hit a bug.

Limits are checked before every model call, so a model that keeps calling tools cannot run
forever or spend without bound. The token budget and the time limit can be overshot by at most
one call: what a call costs is only known after it returns.

The runtime knows nothing about HTTP: the API layer calls ``run`` and stores the reply.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from django.utils import timezone

from apps.agent.llm.base import (
    CompletionConfig,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    Role,
    StopReason,
    ToolCall,
    Usage,
)
from apps.agent.llm.errors import LLMError
from apps.agent.llm.pricing import estimate_cost_usd
from apps.agent.llm.registry import build_provider, completion_config
from apps.agent.models import AgentRun
from apps.agent.tools.crm_tools import default_registry
from apps.agent.tools.registry import ToolContext, ToolRegistry, ToolResult
from apps.agent.trace import RunTracer
from apps.conversations.models import Conversation
from apps.tenants.models import AgentConfig

logger = logging.getLogger(__name__)

Stop = AgentRun.StopReason
MAX_FAILED_TOOL_STREAK = 2


@dataclass(frozen=True)
class RunLimits:
    max_steps: int = 8  # model calls per run
    token_budget: int = 20_000  # input + output + cache tokens per run
    # Wall clock. Plus one last call with its retries (RetryPolicy.total_budget_s) this must stay
    # below service.CLAIM_STALE_AFTER, or a second message could start next to a live run.
    max_seconds: float = 150.0


@dataclass
class AgentResult:
    run: AgentRun
    stop_reason: AgentRun.StopReason
    reply: str
    # The history to send next time: the input plus everything this run kept. It never ends
    # with tool calls that have no results, so it is always valid to send to the provider.
    messages: list[LLMMessage]


@dataclass
class _RunState:
    tracer: RunTracer
    messages: list[LLMMessage]
    config: CompletionConfig
    started: float  # on the loop's clock
    usage: Usage = field(default_factory=Usage)
    llm_calls: int = 0
    # Failed tool results in a row; two mean the agent is stuck (a hand-off rule, ADR-010).
    failed_tool_streak: int = 0
    # Priced per reply: a server-side fallback can answer with a different model.
    cost_usd: Decimal | None = Decimal(0)

    def add(self, response: LLMResponse) -> None:
        self.llm_calls += 1
        usage = response.usage
        cost = estimate_cost_usd(response.model, usage)
        # One unpriced reply makes the total unknown; a partial sum would look like a real cost.
        self.cost_usd = None if cost is None or self.cost_usd is None else self.cost_usd + cost
        self.usage = Usage(
            input_tokens=self.usage.input_tokens + usage.input_tokens,
            output_tokens=self.usage.output_tokens + usage.output_tokens,
            cache_read_input_tokens=self.usage.cache_read_input_tokens + usage.cache_read_input_tokens,
            cache_creation_input_tokens=(
                self.usage.cache_creation_input_tokens + usage.cache_creation_input_tokens
            ),
        )


@dataclass(frozen=True)
class _Outcome:
    stop: AgentRun.StopReason
    reply: str = ""
    error: str = ""


class AgentLoop:
    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        config: CompletionConfig,
        limits: RunLimits | None = None,
        *,
        enabled_tools: list[str] | None = None,
        agent_config: AgentConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.config = config
        self.limits = limits or RunLimits()
        # None = every registered tool. An empty list = no tools.
        self.enabled_tools = enabled_tools
        self.agent_config = agent_config
        self._clock = clock

    @classmethod
    def from_agent_config(
        cls,
        agent_config: AgentConfig,
        *,
        provider: LLMProvider | None = None,
        registry: ToolRegistry | None = None,
    ) -> AgentLoop:
        return cls(
            provider=provider or build_provider(agent_config),
            registry=registry or default_registry(),
            config=completion_config(agent_config),
            limits=RunLimits(max_steps=agent_config.max_steps, token_budget=agent_config.token_budget),
            enabled_tools=list(agent_config.enabled_tools),
            agent_config=agent_config,
        )

    # --- public ------------------------------------------------------------------------------

    def run(
        self,
        ctx: ToolContext,
        history: list[LLMMessage],
        *,
        request_id: str | None = None,
        system: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> AgentResult:
        """Run the loop for one customer message.

        ``system`` replaces the configured system prompt for this run (the Context Builder adds
        rules, customer and KB articles); ``context`` is a summary of how it was built. Both are
        stored on the run, so the trace shows exactly what the model was given.
        """
        config = self.config if system is None else self.config.model_copy(update={"system": system})
        run = AgentRun.objects.create(
            tenant=ctx.tenant,
            conversation=ctx.conversation,
            agent_config=self.agent_config,
            request_id=request_id or uuid.uuid4().hex,
            prompt_version=self.agent_config.prompt_version if self.agent_config else "",
            provider=self.provider.name,
            model=self.config.model,
            max_steps=self.limits.max_steps,
            token_budget=self.limits.token_budget,
            input_messages=[m.model_dump(mode="json") for m in history],
            system_prompt=config.system,
            context=context or {},
        )
        started = self._clock()
        state = _RunState(tracer=RunTracer(run), messages=list(history), config=config, started=started)
        try:
            outcome = self._loop(ctx, state)
        except Exception as error:
            # A bug in a tool, the trace or the loop: finish the run and let the caller apologise
            # or hand off, instead of a 500 with a half-written trace.
            logger.exception("agent loop failed", extra={"request_id": run.request_id, "run_id": run.pk})
            reason = f"internal error: {type(error).__name__}"
            self._close_open_tool_calls(state)
            try:
                state.tracer.error(reason, error_type=type(error).__name__)
            except Exception:
                # The failure may have been the database itself; still try to finish the run.
                logger.exception("could not trace the error", extra={"run_id": run.pk})
            outcome = _Outcome(Stop.ERROR, error=reason)
        self._finish(run, state, outcome, latency_ms=self._ms_since(started))
        return AgentResult(run=run, stop_reason=outcome.stop, reply=outcome.reply, messages=state.messages)

    # --- the loop ----------------------------------------------------------------------------

    def _loop(self, ctx: ToolContext, state: _RunState) -> _Outcome:
        specs = self.registry.specs(self.enabled_tools)
        while True:
            if state.llm_calls >= self.limits.max_steps:
                return _Outcome(Stop.MAX_STEPS)
            if state.usage.total_tokens >= self.limits.token_budget:
                return _Outcome(Stop.BUDGET_EXCEEDED)
            if self._out_of_time(state):
                return self._time_limit()

            started = self._clock()
            try:
                response = self.provider.complete(state.messages, specs, state.config)
            except LLMError as error:
                # The provider already retried (RetryingProvider); this is final for the run.
                reason = f"{type(error).__name__}: {error}"
                state.tracer.error(
                    reason, error_type=type(error).__name__, latency_ms=self._ms_since(started)
                )
                return _Outcome(Stop.ERROR, error=reason)
            latency_ms = self._ms_since(started)
            state.add(response)

            over_budget = state.usage.total_tokens > self.limits.token_budget
            out_of_time = self._out_of_time(state)
            wants_tools = response.stop_reason is StopReason.TOOL_USE and bool(response.tool_calls)
            # Keep the reply in the history only if the history stays valid: a final answer, or
            # tool calls we are about to answer with results.
            keep = response.stop_reason is StopReason.END_TURN or (
                wants_tools and not over_budget and not out_of_time
            )
            message = response.as_message()
            state.tracer.llm_call(response, message, latency_ms=latency_ms, appended=keep)
            if keep:
                state.messages.append(message)

            if response.stop_reason is StopReason.END_TURN:
                # Already paid for: return the answer even if this call went over a limit.
                return _Outcome(Stop.FINAL_ANSWER, reply=response.text)
            if response.stop_reason is StopReason.REFUSAL:
                self._hand_off_after_refusal(ctx, response)
                return _Outcome(Stop.HANDOFF)
            if not wants_tools:
                # max_tokens (output cut off, tool input may be incomplete) or an unknown reason.
                return _Outcome(Stop.ERROR, error=f"model stopped with {response.stop_reason.value}")
            if over_budget:
                # Don't run tools (writes!) whose results the model would never see.
                return _Outcome(Stop.BUDGET_EXCEEDED)
            if out_of_time:
                return self._time_limit()

            for call in response.tool_calls:
                self._run_tool(call, ctx, state)
            if state.failed_tool_streak >= MAX_FAILED_TOOL_STREAK:
                self._hand_off(ctx, reason="no_progress", summary="Two tool calls in a row failed.")
                # Not the model's "let me try again": the service sends the fixed hand-off text.
                return _Outcome(Stop.HANDOFF, reply="")

            # Read the status from the database: a tool may have saved another Conversation
            # instance than the one in ctx (e.g. the confirm gate).
            ctx.conversation.refresh_from_db(fields=["status", "handoff_reason", "handoff_summary"])
            if ctx.conversation.status == Conversation.Status.HANDED_OFF:
                return _Outcome(Stop.HANDOFF, reply=response.text)
            if ctx.conversation.status == Conversation.Status.AWAITING_CONFIRMATION:
                return _Outcome(Stop.AWAITING_CONFIRMATION, reply=response.text)

    def _out_of_time(self, state: _RunState) -> bool:
        return self._clock() - state.started >= self.limits.max_seconds

    def _time_limit(self) -> _Outcome:
        return _Outcome(Stop.BUDGET_EXCEEDED, error=f"time limit of {self.limits.max_seconds:g} s reached")

    def _run_tool(self, call: ToolCall, ctx: ToolContext, state: _RunState) -> None:
        state.tracer.tool_call(call.id, call.name, call.arguments)
        started = self._clock()
        if self.enabled_tools is not None and call.name not in self.enabled_tools:
            # Only enabled tools are offered, but never trust the model to stay inside them.
            result = ToolResult.failure(f"Tool {call.name!r} is not available.")
        else:
            result = self.registry.execute(call, ctx)
        message = LLMMessage.tool_result(call.id, result.to_content(), is_error=not result.ok)
        state.tracer.tool_result(
            message,
            name=call.name,
            ok=result.ok,
            replayed=result.replayed,
            latency_ms=self._ms_since(started),
        )
        state.messages.append(message)
        state.failed_tool_streak = 0 if result.ok else state.failed_tool_streak + 1

    def _close_open_tool_calls(self, state: _RunState) -> None:
        """After a crash mid-batch, answer every unanswered tool call with an error result.

        The provider rejects a history where a tool call has no result, so without this the
        returned history (and the one rebuilt from the trace) could not be sent next turn.
        """
        last = next((m for m in reversed(state.messages) if m.role is Role.ASSISTANT), None)
        if last is None or not last.tool_calls:
            return
        answered = {m.tool_call_id for m in state.messages if m.role is Role.TOOL}
        for call in last.tool_calls:
            if call.id in answered:
                continue
            message = LLMMessage.tool_result(
                call.id, '{"error": "Internal error, the tool did not run."}', is_error=True
            )
            state.messages.append(message)
            try:
                state.tracer.tool_result(message, name=call.name, ok=False, replayed=False, latency_ms=0)
            except Exception:
                logger.exception("could not trace a closing tool result")

    def _hand_off_after_refusal(self, ctx: ToolContext, response: LLMResponse) -> None:
        category = f" (category: {response.refusal_category})" if response.refusal_category else ""
        self._hand_off(ctx, reason="refusal", summary=f"The model declined to continue{category}.")

    def _hand_off(self, ctx: ToolContext, *, reason: str, summary: str) -> None:
        conversation = ctx.conversation
        conversation.pending_action = None  # a person takes over; nothing waits for a yes any more
        conversation.status = Conversation.Status.HANDED_OFF
        conversation.handoff_reason = reason
        conversation.handoff_summary = summary
        conversation.save(
            update_fields=["pending_action", "status", "handoff_reason", "handoff_summary", "updated_at"]
        )

    # --- bookkeeping -------------------------------------------------------------------------

    def _finish(self, run: AgentRun, state: _RunState, outcome: _Outcome, *, latency_ms: int) -> None:
        usage = state.usage
        run.stop_reason = outcome.stop
        run.error = outcome.error
        run.llm_calls = state.llm_calls
        run.input_tokens = usage.input_tokens
        run.output_tokens = usage.output_tokens
        run.cache_read_input_tokens = usage.cache_read_input_tokens
        run.cache_creation_input_tokens = usage.cache_creation_input_tokens
        run.total_tokens = usage.total_tokens
        run.cost_usd = state.cost_usd
        run.latency_ms = latency_ms
        run.finished_at = timezone.now()
        run.save()
        logger.info(
            "agent.run.finished",
            extra={
                "request_id": run.request_id,
                "run_id": run.pk,
                "stop_reason": run.stop_reason,
                "llm_calls": run.llm_calls,
                "total_tokens": run.total_tokens,
                "cost_usd": str(run.cost_usd) if run.cost_usd is not None else None,
                "latency_ms": latency_ms,
            },
        )

    def _ms_since(self, started: float) -> int:
        return max(0, round((self._clock() - started) * 1000))
