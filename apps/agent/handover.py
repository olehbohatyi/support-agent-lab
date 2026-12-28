"""The time a person has the conversation: wait, answer, give it back to the agent (ADR-027).

No model runs here. While a conversation is handed off, the customer's messages are stored for the
operator, the operator's replies go into the same dialogue, and the agent continues only after the
operator gives the conversation back.

Every change happens under the row lock of the conversation, like the claim in ``service``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from django.db import transaction
from django.db.models import Case, F, OuterRef, QuerySet, Subquery, When

from apps.agent.service import (
    ChatError,
    ConversationBusyError,
    ErrorCode,
    RequestIdReusedError,
    being_processed,
)
from apps.conversations.models import Conversation, Message
from apps.tenants.models import Tenant

MAX_WAITING = 50


class NotHandedOffError(ChatError):
    code = ErrorCode.NOT_HANDED_OFF


class CustomerWaitingError(ChatError):
    code = ErrorCode.CUSTOMER_WAITING


@dataclass(frozen=True)
class StoredMessage:
    conversation: Conversation
    message: Message
    replayed: bool = False


@dataclass(frozen=True)
class HandedOff:
    conversation: Conversation
    waiting_since: datetime | None  # None: the operator wrote last, nobody waits for us


def handed_off(tenant: Tenant) -> list[HandedOff]:
    """The conversations a person has to look after, the longest waiting customer first."""
    messages: QuerySet[Message] = Message.objects.for_tenant(tenant).filter(conversation=OuterRef("pk"))
    # Replies from before this hand-off belong to an earlier one.
    last_reply = messages.filter(
        role=Message.Role.HUMAN_AGENT, created_at__gte=OuterRef("handed_off_at")
    ).order_by("-pk")
    next_question = messages.filter(role=Message.Role.CUSTOMER, pk__gt=OuterRef("last_reply")).order_by("pk")
    found = (
        Conversation.objects.for_tenant(tenant)
        .filter(status=Conversation.Status.HANDED_OFF)
        .select_related("customer")
        .annotate(last_reply=Subquery(last_reply.values("pk")[:1]))
        .annotate(
            waiting_since=Case(
                When(last_reply=None, then=F("handed_off_at")),
                default=Subquery(next_question.values("created_at")[:1]),
            )
        )
        .order_by(F("waiting_since").asc(nulls_last=True), "pk")
    )
    return [HandedOff(c, c.waiting_since) for c in found[:MAX_WAITING]]


def leave_message(
    tenant: Tenant, conversation: Conversation, text: str, *, client_request_id: str | None
) -> StoredMessage:
    """Store a customer message for the operator. The agent does not see it until it is given back."""
    return _store(tenant, conversation, Message.Role.CUSTOMER, text, client_request_id)


def reply(
    tenant: Tenant, conversation: Conversation, text: str, *, client_request_id: str | None
) -> StoredMessage:
    """Store the operator's answer to the customer."""
    return _store(tenant, conversation, Message.Role.HUMAN_AGENT, text, client_request_id)


def give_back(tenant: Tenant, conversation: Conversation) -> Conversation:
    """The agent answers the next customer message again.

    Only after the operator has answered: the agent acts on new messages, so a question that is
    still open now would never get an answer.
    """
    with transaction.atomic():
        locked = _lock(tenant, conversation)
        _require_handed_off(locked)
        last = Message.objects.for_tenant(tenant).filter(conversation=locked).order_by("-pk").first()
        if last is None or last.role != Message.Role.HUMAN_AGENT:
            raise CustomerWaitingError("Answer the customer before giving the conversation back.")
        locked.status = Conversation.Status.OPEN
        locked.handoff_reason = locked.handoff_summary = ""
        locked.save(update_fields=["status", "handoff_reason", "handoff_summary", "updated_at"])
    return locked


def _store(
    tenant: Tenant, conversation: Conversation, role: Message.Role, text: str, client_request_id: str | None
) -> StoredMessage:
    with transaction.atomic():
        locked = _lock(tenant, conversation)
        if client_request_id:
            # Checked before the status: a retry may arrive after the conversation was given back.
            earlier = (
                Message.objects.for_tenant(tenant)
                .filter(conversation=locked, role=role, request_id=client_request_id)
                .first()
            )
            if earlier is not None:
                if earlier.content != text:
                    raise RequestIdReusedError("This X-Request-ID was already used for another message.")
                return StoredMessage(locked, earlier, replayed=True)
        _require_handed_off(locked)
        message = Message.objects.create(
            tenant=tenant, conversation=locked, role=role, content=text, request_id=client_request_id or ""
        )
    return StoredMessage(locked, message)


def _lock(tenant: Tenant, conversation: Conversation) -> Conversation:
    return Conversation.objects.for_tenant(tenant).select_for_update().get(pk=conversation.pk)


def _require_handed_off(locked: Conversation) -> None:
    # The run that hands off sets the status first and stores its messages at the end.
    if being_processed(locked):
        raise ConversationBusyError("The agent is still finishing a message of this conversation.")
    if not locked.handed_off:
        raise NotHandedOffError("The conversation is not with a person.")
