"""Chat service: what the API does with a customer message. No HTTP types in here (views are thin).

One customer message = one agent run:
1. refuse if the conversation is with a human or closed;
2. store the customer message;
3. build the history from stored messages and run the loop;
4. pick the reply (the model's answer, or a fixed fallback when the run stopped without one);
5. hand off when the agent could not finish (max_steps, budget_exceeded, error);
6. store the reply on the run and as an assistant message.

A request repeated with the same client ``X-Request-ID`` returns the stored reply of the first
run instead of running the agent (and its write tools) again.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from apps.agent.llm.base import LLMMessage, Role
from apps.agent.loop import AgentLoop
from apps.agent.models import AgentRun
from apps.agent.tools.registry import ToolContext
from apps.conversations.models import Conversation, Message
from apps.crm_mock.models import Customer
from apps.tenants.models import AgentConfig, Tenant

AGENT_NAME = "support"
Stop = AgentRun.StopReason

# Shown when the run ended without text from the model. The demo tenants are German utilities.
FALLBACK_REPLIES: dict[str, str] = {
    Stop.HANDOFF: "Ich leite Ihr Anliegen an eine Kollegin oder einen Kollegen weiter. Sie melden sich bald.",
    Stop.AWAITING_CONFIRMATION: "Bitte bestätigen Sie die Änderung mit „Ja“.",
    Stop.FINAL_ANSWER: "Wie kann ich Ihnen sonst helfen?",
}
NOT_FINISHED_REPLY = (
    "Entschuldigung, das konnte ich gerade nicht abschließend klären. "
    "Ich leite Ihr Anliegen an eine Kollegin oder einen Kollegen weiter."
)
# The agent gave up: a person takes over instead of leaving the customer stuck.
_HAND_OFF_ON = {Stop.MAX_STEPS: "agent_limit", Stop.BUDGET_EXCEEDED: "agent_limit", Stop.ERROR: "agent_error"}


class ChatError(Exception):
    code = "chat_error"


class UnknownCustomerError(ChatError):
    code = "unknown_customer"


class ConversationNotOpenError(ChatError):
    code = "conversation_not_open"


class DuplicateRequestInProgressError(ChatError):
    code = "request_in_progress"


class AgentNotConfiguredError(ChatError):
    code = "agent_not_configured"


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


def post_customer_message(
    tenant: Tenant,
    conversation: Conversation,
    text: str,
    *,
    request_id: str,
    client_request_id: str | None = None,
) -> ChatReply:
    if client_request_id:
        previous = (
            AgentRun.objects.for_tenant(tenant)
            .filter(conversation=conversation, request_id=client_request_id)
            .first()
        )
        if previous is not None:
            if not previous.stop_reason:
                raise DuplicateRequestInProgressError("This request is still being processed.")
            return ChatReply(conversation, previous, previous.reply, previous.stop_reason, replayed=True)

    if conversation.status in {Conversation.Status.HANDED_OFF, Conversation.Status.CLOSED}:
        raise ConversationNotOpenError(f"The conversation is {conversation.status}.")
    config = AgentConfig.objects.for_tenant(tenant).filter(name=AGENT_NAME, is_active=True).first()
    if config is None:
        raise AgentNotConfiguredError("No active agent configuration for this tenant.")

    Message.objects.create(tenant=tenant, conversation=conversation, role=Message.Role.CUSTOMER, content=text)
    ctx = ToolContext(tenant=tenant, conversation=conversation, customer=conversation.customer)
    result = make_loop(config).run(ctx, build_history(tenant, conversation), request_id=request_id)

    stop = result.stop_reason
    if stop in _HAND_OFF_ON and conversation.status != Conversation.Status.HANDED_OFF:
        _hand_off(conversation, reason=_HAND_OFF_ON[stop], stop=stop)
    reply = result.reply or FALLBACK_REPLIES.get(stop, NOT_FINISHED_REPLY)

    run = result.run
    run.reply = reply
    run.save(update_fields=["reply"])
    Message.objects.create(
        tenant=tenant, conversation=conversation, role=Message.Role.ASSISTANT, content=reply
    )
    return ChatReply(conversation, run, reply, stop)


def build_history(tenant: Tenant, conversation: Conversation) -> list[LLMMessage]:
    """The stored dialogue as model messages: customer → user, assistant → assistant.

    Text only: tool calls of earlier runs are not replayed; their outcome is in the answers.
    A token-based history window is the Context Builder's job (B-07).
    """
    roles = {Message.Role.CUSTOMER: Role.USER, Message.Role.ASSISTANT: Role.ASSISTANT}
    messages = Message.objects.for_tenant(tenant).filter(conversation=conversation)
    return [LLMMessage(role=roles[m.role], content=m.content) for m in messages if m.role in roles]


def _hand_off(conversation: Conversation, *, reason: str, stop: str) -> None:
    conversation.status = Conversation.Status.HANDED_OFF
    conversation.handoff_reason = reason
    conversation.handoff_summary = f"The agent stopped without finishing ({stop}). See the run trace."
    conversation.save(update_fields=["status", "handoff_reason", "handoff_summary", "updated_at"])
