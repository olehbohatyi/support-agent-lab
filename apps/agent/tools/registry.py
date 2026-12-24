"""Tool registry: schemas for the model, validation and safe execution for the agent loop.

The loop never calls a handler directly. ``ToolRegistry.execute`` always returns a
``ToolResult`` — it never raises — so a bad tool call becomes text the model can react to
instead of a crashed conversation:

1. unknown tool            -> error result, nothing runs;
2. arguments fail pydantic -> error result with the field errors, nothing runs;
3. handler raises ToolError (a business rule) -> error result with that message;
4. anything else           -> logged, generic error result (internals are not leaked);
5. write tools are idempotent: same conversation + tool + arguments returns the stored result;
6. tools that need confirmation are not run: the call becomes the conversation's pending action.

Tools never take a customer id as an argument: they act on ``ToolContext.customer``, the
customer bound to the conversation. The model cannot point a tool at someone else's data.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from django.db import transaction
from pydantic import BaseModel, ConfigDict, ValidationError

from apps.agent.language import Language
from apps.agent.llm.base import ToolCall, ToolSpec
from apps.agent.models import ToolInvocation
from apps.conversations.models import Conversation
from apps.crm_mock.models import Customer
from apps.tenants.models import Tenant

logger = logging.getLogger(__name__)


class ToolArgs(BaseModel):
    """Base for tool argument models: unknown fields are rejected, not ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolError(Exception):
    """A business-rule failure the model should see and react to (e.g. "contract not found")."""


@dataclass(frozen=True)
class ToolContext:
    tenant: Tenant
    conversation: Conversation
    customer: Customer | None
    language: Language = "de"  # of the fixed texts the customer sees

    def require_customer(self) -> Customer:
        if self.customer is None:
            raise ToolError("The customer is not identified yet. Ask for their customer number first.")
        return self.customer


class ToolResult(BaseModel):
    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    # True when a write tool returned a stored result instead of running again.
    replayed: bool = False

    @classmethod
    def success(cls, data: dict[str, Any]) -> ToolResult:
        return cls(ok=True, data=data)

    @classmethod
    def failure(cls, error: str) -> ToolResult:
        return cls(ok=False, error=error)

    def to_content(self) -> str:
        """What the model reads in the tool_result block."""
        payload = self.data if self.ok else {"error": self.error}
        return json.dumps(payload, ensure_ascii=False, default=str, sort_keys=True)


Handler = Callable[[ToolContext, Any], dict[str, Any]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[ToolArgs]
    handler: Handler
    # Write tools change data: they are idempotent here.
    writes: bool = False
    # Confirm gate (apps.agent.guardrails): a model call only stores the action; it runs after
    # the customer's explicit yes. ``confirm_question(args, language)`` is what the customer sees.
    requires_confirmation: bool = False
    confirm_question: Callable[[Any, str], str] | None = None

    def confirmation_question(self, args: ToolArgs, language: str) -> str:
        if self.confirm_question is None:
            return f"Confirm {self.name} with {args.model_dump(mode='json')}? (yes / no)"
        return self.confirm_question(args, language)

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=strict_schema(self.args_model),
            strict=True,
        )


# Keywords strict tool use does not support. Pydantic still enforces them in execute().
_UNSUPPORTED_STRICT_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
    }
)


def _strip_unsupported(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_unsupported(v) for k, v in node.items() if k not in _UNSUPPORTED_STRICT_KEYWORDS}
    if isinstance(node, list):
        return [_strip_unsupported(v) for v in node]
    return node


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema for strict tool use: every property required, no extra properties,
    no constraint keywords the API would reject (they stay enforced by pydantic)."""
    schema: dict[str, Any] = _strip_unsupported(model.model_json_schema())
    schema["additionalProperties"] = False
    schema["required"] = sorted(schema.get("properties", {}))
    return schema


def idempotency_key(conversation_id: int, tool_name: str, arguments: dict[str, Any]) -> str:
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{conversation_id}:{tool_name}:{canonical}".encode()).hexdigest()


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self, enabled: list[str] | None = None) -> list[ToolSpec]:
        """Tool definitions for the model, in a stable order (stable order keeps prompt caching)."""
        names = self.names if enabled is None else sorted(n for n in enabled if n in self._tools)
        return [self._tools[n].spec() for n in names]

    def execute(self, call: ToolCall, ctx: ToolContext, *, confirmed: bool = False) -> ToolResult:
        """Run a tool call. ``confirmed`` is set only by the service, after the customer's yes."""
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult.failure(f"Unknown tool {call.name!r}.")
        try:
            args = tool.args_model.model_validate(call.arguments)
        except ValidationError as error:
            return ToolResult.failure(f"Invalid arguments for {call.name}: {_format_errors(error)}")
        if tool.requires_confirmation and not confirmed:
            # Imported here: guardrails builds on this module (no import cycle at load time).
            from apps.agent.guardrails import request_confirmation

            return request_confirmation(tool, args, ctx)
        if tool.writes:
            return self._execute_write(tool, args, ctx)
        return self._run(tool, args, ctx)

    def _run(self, tool: Tool, args: ToolArgs, ctx: ToolContext) -> ToolResult:
        try:
            return ToolResult.success(tool.handler(ctx, args))
        except ToolError as error:
            return ToolResult.failure(str(error))
        except Exception:
            logger.exception("tool handler failed", extra={"tool": tool.name})
            return ToolResult.failure(
                f"{tool.name} failed because of an internal error. Try again or hand off."
            )

    def _execute_write(self, tool: Tool, args: ToolArgs, ctx: ToolContext) -> ToolResult:
        """Run a write tool at most once per *consecutive* identical call.

        A stored result is replayed only if it is the latest write of this tool in the
        conversation. So A, A replays the first A (a retry or the model repeating itself),
        while A, B, A runs A again (the customer changed their mind back).
        """
        arguments = args.model_dump(mode="json")
        key = idempotency_key(ctx.conversation.pk, tool.name, arguments)

        # One transaction: the write and its idempotency record commit together or not at all.
        with transaction.atomic():
            # Serialize writes within a conversation: a concurrent identical call waits here
            # and then sees the first call's record, instead of writing twice.
            conversations = Conversation.objects.for_tenant(ctx.tenant)
            conversations.select_for_update().filter(pk=ctx.conversation.pk).exists()
            latest = (
                ToolInvocation.objects.for_tenant(ctx.tenant)
                .filter(conversation=ctx.conversation, tool_name=tool.name)
                .order_by("-created_at", "-id")
                .first()
            )
            if latest is not None and latest.idempotency_key == key:
                return ToolResult.model_validate({**latest.result, "replayed": True})

            result = self._run(tool, args, ctx)
            if not result.ok:
                # A failed call wrote nothing; don't remember it, so a corrected retry can run.
                transaction.set_rollback(True)
                return result
            ToolInvocation.objects.create(
                tenant=ctx.tenant,
                conversation=ctx.conversation,
                tool_name=tool.name,
                idempotency_key=key,
                arguments=arguments,
                result=result.model_dump(mode="json", exclude={"replayed"}),
            )
            return result


def _format_errors(error: ValidationError) -> str:
    parts = []
    for item in error.errors():
        where = ".".join(str(p) for p in item["loc"]) or "arguments"
        parts.append(f"{where}: {item['msg']}")
    return "; ".join(parts)
