"""Guardrails (ADR-010): confirm gate and deterministic hand-off rules.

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

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from django.db import transaction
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
    # NFKD leaves ß alone, so it is spelled out (scheiß -> scheiss).
    decomposed = unicodedata.normalize("NFKD", text.lower().replace("ß", "ss"))
    ascii_only = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", ascii_only).split())


def is_explicit_yes(text: str) -> bool:
    return _normalise(text) in _EXPLICIT_YES


# --- confirm gate ------------------------------------------------------------------------------


# Told to the customer by the service, not left to the model: a confirmed change is reported even
# when the model call that follows fails.
CHANGE_SAVED = {
    "de": "Vielen Dank, Ihre Änderung ist gespeichert.",
    "en": "Thank you, your change has been saved.",
}
CHANGE_FAILED = {
    "de": "Die Änderung konnte leider nicht gespeichert werden.",
    "en": "Sorry, the change could not be saved.",
}


@dataclass(frozen=True)
class ConfirmationOutcome:
    """What happened to a pending action.

    ``note`` goes to the model through the system prompt. It is built only from fixed text and
    the tool name, never from the stored arguments: those came from the model and may carry text
    copied from a customer message or an article, which must not reach system-prompt authority.
    ``customer_message`` is the fixed text the customer gets when a confirmed change was run.
    """

    note: str
    executed: bool
    result: ToolResult | None = None
    customer_message: str = ""


def request_confirmation(tool: Tool, args: ToolArgs, ctx: ToolContext) -> ToolResult:
    """Store the call as the conversation's pending action instead of running it."""
    conversation = ctx.conversation
    conversation.refresh_from_db(fields=["status", "pending_action"])
    if conversation.handed_off:
        # The same model reply handed off first: asking for a "yes" now would undo the hand-off.
        return ToolResult.success(
            {
                "status": "not_requested",
                "detail": "The conversation is with a person now. They will handle this change.",
            }
        )
    if conversation.pending_action:
        # Not a failure: the model did nothing wrong, the customer just has to answer first. A
        # failure here would count toward the no_progress hand-off.
        return ToolResult.success(
            {
                "status": "not_requested",
                "detail": "Another change is already waiting for the customer's confirmation. "
                "Ask again after the customer has answered.",
            }
        )
    arguments = args.model_dump(mode="json")
    conversation.pending_action = {
        "tool": tool.name,
        "arguments": arguments,
        "question": tool.confirmation_question(args, ctx.language),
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
    # Clearing and executing commit together: a crash in between rolls back to "still pending"
    # instead of dropping a change the customer confirmed.
    with transaction.atomic():
        _clear_pending(conversation)
        return _resolve(pending, conversation, text, ctx, registry, config)


def _resolve(
    pending: dict[str, Any],
    conversation: Conversation,
    text: str,
    ctx: ToolContext,
    registry: ToolRegistry,
    config: AgentConfig,
) -> ConfirmationOutcome:
    tool = pending["tool"]
    requested_at = datetime.fromisoformat(pending["requested_at"])
    if timezone.now() - requested_at > PENDING_TTL:
        return ConfirmationOutcome(f"The pending change ({tool}) expired and was not made.", False)
    if not is_explicit_yes(text):
        return ConfirmationOutcome(
            f"The customer did not confirm the pending change ({tool}); it was cancelled.", False
        )
    if tool not in config.enabled_tools:
        return ConfirmationOutcome(f"The change ({tool}) is no longer allowed and was not made.", False)

    call = ToolCall(id=f"confirmed-{conversation.pk}", name=tool, arguments=pending["arguments"])
    result = registry.execute(call, ctx, confirmed=True)
    if result.ok:
        note = (
            f"The customer confirmed and the change was made ({tool}). "
            "The customer has already been told it is saved; do not repeat that."
        )
        return ConfirmationOutcome(note, True, result, CHANGE_SAVED[ctx.language])
    # The error text may echo argument values, so it goes in as a quoted JSON string.
    error = json.dumps((result.error or "")[:300], ensure_ascii=False).replace("<", "&lt;")
    note = (
        f"The customer confirmed, but the change failed ({tool}): {error}. "
        "The customer has already been told it was not saved; explain what they can do."
    )
    return ConfirmationOutcome(note, False, result, CHANGE_FAILED[ctx.language])


def _clear_pending(conversation: Conversation) -> None:
    conversation.pending_action = None
    if conversation.status == Conversation.Status.AWAITING_CONFIRMATION:
        conversation.status = Conversation.Status.OPEN
    conversation.save(update_fields=["pending_action", "status", "updated_at"])


# --- hand-off rules ----------------------------------------------------------------------------

# Phrases rather than single words where a word alone is ambiguous: "Sue" is a name, "court" a
# tennis court, "Gericht" also a dish, "Mensch!" an exclamation, "an agent" may be one they spoke to.
# A hand-off closes the conversation to the agent, so a false positive is costly.
DEFAULT_KEYWORDS: dict[str, list[str]] = {
    "customer_request": [
        "mitarbeiter sprechen",
        "mitarbeiterin sprechen",
        "mit einem mitarbeiter",
        "mit einer mitarbeiterin",
        "mit einem menschen",
        "echten menschen",
        "echte person",
        "kundenberater sprechen",
        "talk to a human",
        "speak to a human",
        "talk to a person",
        "speak to a person",
        "real person",
        "real human",
        "human agent",
        "speak to an agent",
        "talk to an agent",
    ],
    "legal": [
        "anwalt",
        "rechtsanwalt",
        "klage",
        "verklagen",
        "verklage",
        "vor gericht",
        "gerichtlich",
        "verbraucherzentrale",
        "lawyer",
        "attorney",
        "sue you",
        "lawsuit",
        "take you to court",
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
