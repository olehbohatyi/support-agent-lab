"""Run trace: every model reply and tool result is written as an AgentStep, in order (PRD M4, M8).

The trace serves two readers:
- a person debugging a run (admin, SQL): what the model saw, said and called, how long it took;
- code: ``reconstruct_messages`` rebuilds the exact message list the loop ended with.

Logs carry ids, kinds, tool names, latency and token counts, never message text or tool
arguments: those may hold personal data and stay in the database.
"""

from __future__ import annotations

import logging
from typing import Any

from apps.agent.llm.base import LLMMessage, LLMResponse
from apps.agent.models import AgentRun, AgentStep

logger = logging.getLogger("apps.agent.trace")


class RunTracer:
    def __init__(self, run: AgentRun) -> None:
        self.run = run
        self._next_index = 0

    def _write(
        self,
        kind: AgentStep.Kind,
        payload: dict[str, Any],
        *,
        latency_ms: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        log_extra: dict[str, Any] | None = None,
    ) -> AgentStep:
        step = AgentStep.objects.create(
            tenant_id=self.run.tenant_id,
            run=self.run,
            index=self._next_index,
            kind=kind,
            payload=payload,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self._next_index += 1
        logger.info(
            "agent.step",
            extra={
                "request_id": self.run.request_id,
                "run_id": self.run.pk,
                "step": step.index,
                "kind": kind.value,
                "latency_ms": latency_ms,
                **(log_extra or {}),
            },
        )
        return step

    def llm_call(
        self, response: LLMResponse, message: LLMMessage, *, latency_ms: int, appended: bool
    ) -> AgentStep:
        return self._write(
            AgentStep.Kind.LLM_CALL,
            {
                "message": message.model_dump(mode="json"),
                # False when the loop stopped on this reply without keeping it in the history
                # (e.g. tool calls it refused to run because the budget was spent).
                "appended": appended,
                "stop_reason": response.stop_reason.value,
                "usage": response.usage.model_dump(),
                "provider": response.provider,
                "model": response.model,
                "refusal_category": response.refusal_category,
                "provider_latency_ms": response.latency_ms,
            },
            latency_ms=latency_ms,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            log_extra={
                "stop_reason": response.stop_reason.value,
                "model": response.model,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "tool_calls": [c.name for c in response.tool_calls],
            },
        )

    def tool_call(self, call_id: str, name: str, arguments: dict[str, Any]) -> AgentStep:
        return self._write(
            AgentStep.Kind.TOOL_CALL,
            {"call_id": call_id, "name": name, "arguments": arguments},
            log_extra={"tool": name},
        )

    def tool_result(
        self, message: LLMMessage, *, name: str, ok: bool, replayed: bool, latency_ms: int
    ) -> AgentStep:
        return self._write(
            AgentStep.Kind.TOOL_RESULT,
            {"message": message.model_dump(mode="json"), "name": name, "ok": ok, "replayed": replayed},
            latency_ms=latency_ms,
            log_extra={"tool": name, "ok": ok, "replayed": replayed},
        )

    def error(self, error: str, *, error_type: str, latency_ms: int = 0) -> AgentStep:
        # The full text (it may echo provider or request content) goes to the DB; logs get the type.
        return self._write(
            AgentStep.Kind.ERROR,
            {"error": error, "error_type": error_type},
            latency_ms=latency_ms,
            log_extra={"error_type": error_type},
        )


def reconstruct_messages(run: AgentRun) -> list[LLMMessage]:
    """The message list the run ended with, rebuilt from the database alone."""
    messages = [LLMMessage.model_validate(m) for m in run.input_messages]
    for step in AgentStep.objects.for_tenant(run.tenant).filter(run=run).order_by("index"):
        kept_reply = step.kind == AgentStep.Kind.LLM_CALL and step.payload.get("appended")
        if kept_reply or step.kind == AgentStep.Kind.TOOL_RESULT:
            messages.append(LLMMessage.model_validate(step.payload["message"]))
    return messages
