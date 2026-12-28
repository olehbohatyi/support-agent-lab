"""Chat service: what the API does with a customer message. No HTTP types in here (views are thin).

One customer message = one agent run:
1. under a lock on the conversation: replay a finished request with the same client id, refuse
   if the conversation is with a human or busy with another message, else claim it;
2. build the history from stored messages plus the new one and run the loop;
3. pick the reply (the model's answer, or a fixed fallback when the run stopped without one);
4. in one transaction: hand off when the agent could not finish (max_steps, budget_exceeded,
   error), store the reply on the run, store the customer and assistant messages;
5. release the claim.

A request repeated with the same client ``X-Request-ID`` returns the stored reply of the first
run instead of running the agent (and its write tools) again. One message per conversation is
processed at a time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from enum import StrEnum

from django.db import transaction
from django.utils import timezone

from apps.agent.context import build_context
from apps.agent.guardrails import HandoffMatch, match_handoff_rules, resolve_pending_action
from apps.agent.language import Language, reply_language
from apps.agent.llm.base import LLMMessage, Role
from apps.agent.loop import AgentLoop
from apps.agent.models import AgentRun
from apps.agent.tools.registry import ToolContext
from apps.conversations.models import Conversation, Message
from apps.crm_mock.models import Customer
from apps.tenants.models import AgentConfig, Tenant

AGENT_NAME = "support"
# Longer than a run can take (RunLimits.max_seconds plus one last model call with retries; a test
# pins this), so only a dead request's claim is ever taken over.
CLAIM_STALE_AFTER = timedelta(minutes=5)
Stop = AgentRun.StopReason

# Shown when the run ended without text from the model.
FALLBACK_REPLIES: dict[Language, dict[str, str]] = {
    "de": {
        Stop.HANDOFF: "Ich leite Ihr Anliegen an eine Kollegin oder einen Kollegen weiter. "
        "Sie melden sich bald.",
        Stop.AWAITING_CONFIRMATION: "Bitte bestätigen Sie die Änderung mit „Ja“.",
        Stop.FINAL_ANSWER: "Wie kann ich Ihnen sonst helfen?",
    },
    "en": {
        Stop.HANDOFF: "I am passing your request on to a colleague. They will get back to you soon.",
        Stop.AWAITING_CONFIRMATION: "Please confirm the change with “yes”.",
        Stop.FINAL_ANSWER: "How else can I help you?",
    },
}
NOT_FINISHED_REPLY: dict[Language, str] = {
    "de": "Entschuldigung, das konnte ich gerade nicht abschließend klären. "
    "Ich leite Ihr Anliegen an eine Kollegin oder einen Kollegen weiter.",
    "en": "Sorry, I could not resolve this just now. I am passing your request on to a colleague.",
}
# The agent gave up: a person takes over instead of leaving the customer stuck.
_HAND_OFF_ON = {Stop.MAX_STEPS: "agent_limit", Stop.BUDGET_EXCEEDED: "agent_limit", Stop.ERROR: "agent_error"}


class ErrorCode(StrEnum):
    """Part of the API contract: channels react to these."""

    UNKNOWN_CUSTOMER = "unknown_customer"
    CONVERSATION_NOT_OPEN = "conversation_not_open"
    REQUEST_IN_PROGRESS = "request_in_progress"
    AGENT_NOT_CONFIGURED = "agent_not_configured"
    CONVERSATION_BUSY = "conversation_busy"
    REQUEST_ID_REUSED = "request_id_reused"
    NOTHING_TO_ANSWER = "nothing_to_answer"
    DRAFT_FAILED = "draft_failed"


class ChatError(Exception):
    code: ErrorCode


class UnknownCustomerError(ChatError):
    code = ErrorCode.UNKNOWN_CUSTOMER


class ConversationNotOpenError(ChatError):
    code = ErrorCode.CONVERSATION_NOT_OPEN


class DuplicateRequestInProgressError(ChatError):
    code = ErrorCode.REQUEST_IN_PROGRESS


class AgentNotConfiguredError(ChatError):
    code = ErrorCode.AGENT_NOT_CONFIGURED


class ConversationBusyError(ChatError):
    code = ErrorCode.CONVERSATION_BUSY


class RequestIdReusedError(ChatError):
    code = ErrorCode.REQUEST_ID_REUSED


@dataclass(frozen=True)
class ChatReply:
    conversation: Conversation
    run: AgentRun
    reply: str
    stop_reason: str
    replayed: bool = False


LoopFactory = Callable[[AgentConfig], AgentLoop]


def _default_loop(config: AgentConfig) -> AgentLoop:
    return AgentLoop.from_agent_config(config)


# Tests swap this to inject a scripted FakeProvider; production builds the configured provider.
make_loop: LoopFactory = _default_loop


def start_conversation(tenant: Tenant, customer_number: str | None) -> Conversation:
    """Open a conversation. The channel (not the model) says who the customer is."""
    customer = None
    if customer_number:
        customer = Customer.objects.for_tenant(tenant).filter(customer_number=customer_number).first()
        if customer is None:
            raise UnknownCustomerError(f"No customer {customer_number} for this tenant.")
    return Conversation.objects.create(tenant=tenant, customer=customer)


def active_config(tenant: Tenant) -> AgentConfig:
    config = AgentConfig.objects.for_tenant(tenant).filter(name=AGENT_NAME, is_active=True).first()
    if config is None:
        raise AgentNotConfiguredError("No active agent configuration for this tenant.")
    return config


def post_customer_message(
    tenant: Tenant,
    conversation: Conversation,
    text: str,
    *,
    request_id: str,
    client_request_id: str | None = None,
    config: AgentConfig | None = None,
) -> ChatReply:
    # The eval runner passes the config it tests (a prompt version, a provider); the API uses the
    # tenant's active one.
    if config is None:
        config = active_config(tenant)
    if config.tenant_id != tenant.pk:
        raise AgentNotConfiguredError("The agent configuration belongs to another tenant.")

    replay = _claim(tenant, conversation, text, request_id=request_id, client_request_id=client_request_id)
    if replay is not None:
        return replay
    try:
        # The customer message is stored together with the reply below, not before the run: a run
        # that dies leaves no half-answered message, and a retry does not store it twice.
        history = build_history(tenant, conversation)
        customer = conversation.customer
        language = reply_language(
            [*(m.content for m in history if m.role == Role.USER), text],
            customer.language if customer else None,
        )
        rule = match_handoff_rules(text, config)
        if rule is not None:
            # A person takes over without asking the model: cheap, predictable, testable.
            # No provider is built either, so a missing API key cannot turn this into an error.
            with transaction.atomic():
                run = _rule_hand_off_run(tenant, conversation, config, rule, text, request_id=request_id)
                reply = FALLBACK_REPLIES[language][Stop.HANDOFF]
                _finish(tenant, conversation, run, text, reply)
            return ChatReply(conversation, run, reply, Stop.HANDOFF)

        ctx = ToolContext(tenant=tenant, conversation=conversation, customer=customer, language=language)
        loop = make_loop(config)
        notes = []
        # Only the customer's own message can confirm a pending change, never the model.
        outcome = resolve_pending_action(conversation, text, ctx, loop.registry, config)
        if outcome is not None:
            notes.append(outcome.note)
        built = build_context(tenant, config, customer, history, text, notes=notes)
        context = built.summary() | ({"confirmation": outcome.note} if outcome else {})
        result = loop.run(ctx, built.messages, request_id=request_id, system=built.system, context=context)
        stop, run = result.stop_reason, result.run
        reply = result.reply or FALLBACK_REPLIES[language].get(stop, NOT_FINISHED_REPLY[language])
        if stop == AgentRun.StopReason.AWAITING_CONFIRMATION:
            conversation.refresh_from_db(fields=["pending_action"])
            if conversation.pending_action:
                # The fixed question built from the stored arguments, not the model's wording:
                # the customer confirms exactly what will be executed.
                reply = conversation.pending_action["question"]
        if outcome is not None and outcome.customer_message:
            # A confirmed change is reported with fixed text, whatever the model did next.
            reply = f"{outcome.customer_message}\n\n{reply}"

        # One transaction: a replay never finds a finished run without its reply and messages.
        with transaction.atomic():
            conversation.refresh_from_db(fields=["status", "handoff_reason", "handoff_summary"])
            if stop in _HAND_OFF_ON and conversation.status != Conversation.Status.HANDED_OFF:
                _hand_off(conversation, reason=_HAND_OFF_ON[stop], stop=stop)
            _finish(tenant, conversation, run, text, reply)
    finally:
        _release(tenant, conversation, request_id)
    return ChatReply(conversation, run, reply, stop)


def _finish(tenant: Tenant, conversation: Conversation, run: AgentRun, text: str, reply: str) -> None:
    """Store the reply on the run and both messages. Called inside the caller's transaction."""
    run.reply = reply
    run.save(update_fields=["reply"])
    for role, content in [(Message.Role.CUSTOMER, text), (Message.Role.ASSISTANT, reply)]:
        Message.objects.create(tenant=tenant, conversation=conversation, role=role, content=content)


def _claim(
    tenant: Tenant, conversation: Conversation, text: str, *, request_id: str, client_request_id: str | None
) -> ChatReply | None:
    """Check for a replay and mark the conversation busy, under a row lock.

    The lock makes "look for an earlier run, then claim" one step: two requests with the same
    id (or two messages in one conversation) cannot both get past it. The claim is released
    when the request ends; a claim older than CLAIM_STALE_AFTER belongs to a process that died
    and is taken over.
    """
    with transaction.atomic():
        locked = Conversation.objects.for_tenant(tenant).select_for_update().get(pk=conversation.pk)
        if client_request_id:
            previous = (
                AgentRun.objects.for_tenant(tenant)
                .filter(conversation=locked, request_id=client_request_id)
                .exclude(reply="")  # finished: the reply is written in the same transaction as the messages
                .first()
            )
            if previous is not None:
                if previous.input_messages and previous.input_messages[-1].get("content") != text:
                    raise RequestIdReusedError("This X-Request-ID was already used for another message.")
                return ChatReply(locked, previous, previous.reply, previous.stop_reason, replayed=True)

        if locked.handed_off:
            raise ConversationNotOpenError(f"The conversation is {locked.status}.")
        now = timezone.now()
        if locked.active_request_id and locked.active_since and now - locked.active_since < CLAIM_STALE_AFTER:
            if locked.active_request_id == client_request_id:
                raise DuplicateRequestInProgressError("This request is still being processed.")
            raise ConversationBusyError("Another message of this conversation is still being processed.")
        if locked.active_request_id:
            # The previous holder died mid-run: close its run so the trace says what happened.
            AgentRun.objects.for_tenant(tenant).filter(conversation=locked, stop_reason="").update(
                stop_reason=AgentRun.StopReason.ERROR,
                error="abandoned: the request did not finish",
                finished_at=now,
            )
        locked.active_request_id = request_id
        locked.active_since = now
        locked.save(update_fields=["active_request_id", "active_since"])
    conversation.status = locked.status
    return None


def _release(tenant: Tenant, conversation: Conversation, request_id: str) -> None:
    # A queryset update: it must not overwrite the status that tools or the hand-off just saved.
    Conversation.objects.for_tenant(tenant).filter(pk=conversation.pk, active_request_id=request_id).update(
        active_request_id="", active_since=None
    )


def build_history(tenant: Tenant, conversation: Conversation) -> list[LLMMessage]:
    """The stored dialogue as model messages: customer → user, assistant → assistant.

    Text only: tool calls of earlier runs are not replayed; their outcome is in the answers.
    The Context Builder (apps.agent.context) cuts it to a token window.
    """
    roles: dict[str, Role] = {Message.Role.CUSTOMER: Role.USER, Message.Role.ASSISTANT: Role.ASSISTANT}
    messages = Message.objects.for_tenant(tenant).filter(conversation=conversation)
    return [LLMMessage(role=roles[m.role], content=m.content) for m in messages if m.role in roles]


def _rule_hand_off_run(
    tenant: Tenant,
    conversation: Conversation,
    config: AgentConfig,
    rule: HandoffMatch,
    text: str,
    *,
    request_id: str,
) -> AgentRun:
    """Hand off by rule and record it as a run with no model calls, so the trace shows why."""
    conversation.pending_action = None  # a pending change is dropped when a person takes over
    conversation.status = Conversation.Status.HANDED_OFF
    conversation.handoff_reason = rule.reason
    conversation.handoff_summary = f"Hand-off rule '{rule.reason}' matched (keyword '{rule.keyword}')."
    conversation.save(
        update_fields=["pending_action", "status", "handoff_reason", "handoff_summary", "updated_at"]
    )
    return AgentRun.objects.create(
        tenant=tenant,
        conversation=conversation,
        agent_config=config,
        request_id=request_id,
        prompt_version=config.prompt_version,
        provider=config.provider,
        model=config.model,
        max_steps=config.max_steps,
        token_budget=config.token_budget,
        input_messages=[LLMMessage.user(text).model_dump(mode="json")],
        context={"handoff_rule": {"reason": rule.reason, "keyword": rule.keyword}},
        stop_reason=AgentRun.StopReason.HANDOFF,
        cost_usd=Decimal(0),
        finished_at=timezone.now(),
    )


def _hand_off(conversation: Conversation, *, reason: str, stop: str) -> None:
    conversation.status = Conversation.Status.HANDED_OFF
    conversation.handoff_reason = reason
    conversation.handoff_summary = f"The agent stopped without finishing ({stop}). See the run trace."
    conversation.save(update_fields=["status", "handoff_reason", "handoff_summary", "updated_at"])
