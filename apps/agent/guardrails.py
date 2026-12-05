"""Guardrails (PRD M6): confirm gate and deterministic hand-off rules.

Confirm gate. A tool marked ``requires_confirmation`` never runs when the model calls it. The
call is validated and stored on the conversation as the *pending action*, the conversation goes
to ``awaiting_confirmation``, and the customer is asked a fixed question built from the stored
arguments. Only the customer's next message can confirm it, and only an explicit "yes": then
the service (not the model) runs exactly the stored call. So neither the model, nor a
knowledge-base article, nor text the customer pastes can make a write happen by itself.

Hand-off rules. Some messages go to a person without asking the model at all: an explicit
request for a human, a legal matter, abuse. Matching is on whole words, in German and English;
a tenant can add words in ``AgentConfig.handoff_rules["keywords"]``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from django.utils import timezone

from apps.agent.llm.base import ToolCall
from apps.agent.tools.registry import Tool, ToolArgs, ToolContext, ToolRegistry, ToolResult
from apps.conversations.models import Conversation
from apps.tenants.models import AgentConfig

PENDING_TTL = timedelta(minutes=30)

# The whole message (after normalising) must be one of these. "ja, aber Hausnummer 7" is not a yes.
_EXPLICIT_YES = {
    "ja",
    "ja bitte",
    "jawohl",
    "ja gerne",
    "ja genau",
    "ja das stimmt",
    "ja richtig",
    "ich bestatige",
    "bestatigt",
    "bestatige",
    "yes",
    "yes please",
    "yes confirm",
    "i confirm",
    "confirm",
    "confirmed",
    "correct",
    "yes correct",
}


def _normalise(text: str) -> str:
    # Lowercase, strip accents (bestätige -> bestatige), drop punctuation, collapse spaces.
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_only = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", ascii_only).split())


def is_explicit_yes(text: str) -> bool:
    return _normalise(text) in _EXPLICIT_YES


# --- confirm gate ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfirmationOutcome:
    """What happened to a pending action; told to the model through the system prompt."""

    note: str
    executed: bool
    result: ToolResult | None = None


def request_confirmation(tool: Tool, args: ToolArgs, ctx: ToolContext) -> ToolResult:
    """Store the call as the conversation's pending action instead of running it."""
    conversation = ctx.conversation
    conversation.refresh_from_db(fields=["status", "pending_action"])
    if conversation.pending_action:
        return ToolResult.failure("Another change is already waiting for the customer's confirmation.")
    language = ctx.customer.language if ctx.customer else "de"
    arguments = args.model_dump(mode="json")
    conversation.pending_action = {
        "tool": tool.name,
        "arguments": arguments,
        "question": tool.confirmation_question(args, language),
        "requested_at": timezone.now().isoformat(),
    }
    conversation.status = Conversation.Status.AWAITING_CONFIRMATION
    conversation.save(update_fields=["pending_action", "status", "updated_at"])
    return ToolResult.success(
        {
            "status": "awaiting_customer_confirmation",
            "detail": "Not executed. The customer is asked to confirm; it runs only after an explicit yes.",
        }
    )


def resolve_pending_action(
    conversation: Conversation, text: str, ctx: ToolContext, registry: ToolRegistry, config: AgentConfig
) -> ConfirmationOutcome | None:
    """Called with the customer's message while a change waits. Executes it on an explicit yes."""
    pending = conversation.pending_action
    if not pending:
        return None
    _clear_pending(conversation)

    requested_at = datetime.fromisoformat(pending["requested_at"])
    description = f"{pending['tool']} with {pending['arguments']}"
    if timezone.now() - requested_at > PENDING_TTL:
        return ConfirmationOutcome(f"The pending change ({description}) expired and was not made.", False)
    if not is_explicit_yes(text):
        return ConfirmationOutcome(
            f"The customer did not confirm the pending change ({description}); it was cancelled.",
            False,
        )
    if pending["tool"] not in config.enabled_tools:
        return ConfirmationOutcome(
            f"The change ({description}) is no longer allowed and was not made.", False
        )

    call = ToolCall(id=f"confirmed-{conversation.pk}", name=pending["tool"], arguments=pending["arguments"])
    result = registry.execute(call, ctx, confirmed=True)
    if result.ok:
        note = f"The customer confirmed and the change was made: {description}. Result: {result.to_content()}"
    else:
        note = f"The customer confirmed, but the change failed: {result.error}"
    return ConfirmationOutcome(note, executed=result.ok, result=result)


def _clear_pending(conversation: Conversation) -> None:
    conversation.pending_action = None
    if conversation.status == Conversation.Status.AWAITING_CONFIRMATION:
        conversation.status = Conversation.Status.OPEN
    conversation.save(update_fields=["pending_action", "status", "updated_at"])


# --- hand-off rules ----------------------------------------------------------------------------

DEFAULT_KEYWORDS: dict[str, list[str]] = {
    "customer_request": [
        "mitarbeiter",
        "mitarbeiterin",
        "mensch",
        "echte person",
        "kundenberater",
        "human",
        "real person",
        "an agent",
        "a person",
        "someone real",
    ],
    "legal": [
        "anwalt",
        "rechtsanwalt",
        "klage",
        "verklagen",
        "gericht",
        "verbraucherzentrale",
        "lawyer",
        "attorney",
        "sue",
        "lawsuit",
        "court",
        "legal action",
    ],
    "abuse": ["idiot", "idioten", "arschloch", "scheiss", "scheisse", "fuck", "stupid bot", "dumme maschine"],
}


@dataclass(frozen=True)
class HandoffMatch:
    reason: str
    keyword: str


def match_handoff_rules(text: str, config: AgentConfig) -> HandoffMatch | None:
    normalised = f" {_normalise(text)} "
    keywords = {reason: list(words) for reason, words in DEFAULT_KEYWORDS.items()}
    extra: Any = (config.handoff_rules or {}).get("keywords", {})
    if isinstance(extra, dict):
        for reason, words in extra.items():
            if isinstance(words, list):
                keywords.setdefault(str(reason), []).extend(str(w) for w in words)
    for reason, words in keywords.items():
        for word in words:
            if f" {_normalise(word)} " in normalised:
                return HandoffMatch(reason=reason, keyword=word)
    return None
