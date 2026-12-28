"""What the chat API returns (ADR-023).

The views build their responses from these models and the OpenAPI schema is generated from them,
so the documentation cannot drift from the code.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, RootModel

from apps.agent.models import AgentRun, AgentStep
from apps.agent.service import ErrorCode
from apps.conversations.models import Conversation, Message


class ConversationOut(BaseModel):
    id: int
    status: Conversation.Status
    customer_number: str | None
    handoff_reason: str | None = Field(description="Why a person takes over; null unless handed off.")
    handoff_summary: str | None = Field(description="What the person who takes over should know.")
    created_at: datetime


class KbArticleOut(BaseModel):
    title: str | None = Field(description="Null for runs stored before titles were recorded.")
    source_path: str


class MessageOut(BaseModel):
    role: Message.Role
    content: str
    created_at: datetime


class StepOut(BaseModel):
    index: int
    kind: AgentStep.Kind
    latency_ms: int
    payload: dict[str, Any] = Field(
        description="Depends on `kind`: the model's message, the call or its result."
    )


class SummaryOut(BaseModel):
    text: str
    messages: int = Field(description="How many of the oldest messages it replaces.")
    total_tokens: int = Field(description="Spent on writing it for this run; 0 when it was reused.")
    cost_usd: str | None


class RunOut(BaseModel):
    id: int
    request_id: str
    stop_reason: AgentRun.StopReason | None = Field(description="Null while the run is still going.")
    prompt_version: str
    provider: str
    model: str
    llm_calls: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: str | None = Field(description="A decimal as text; null when the model has no known price.")
    latency_ms: int
    started_at: datetime
    kb_articles: list[KbArticleOut]
    # A confirmed write runs in code before the loop starts, so it is not among the steps.
    confirmation: str | None = Field(
        description="What happened to a change that was waiting when the message came in. "
        "It runs before the first step, so it is not in `steps`."
    )
    summary: SummaryOut | None = Field(
        description="The summary the model got instead of the oldest messages; null while all of them fit. "
        "Its tokens are not part of the run's totals."
    )
    steps: list[StepOut]


class ConversationDetailOut(ConversationOut):
    messages: list[MessageOut]
    runs: list[RunOut] = Field(description="The trace: one run per customer message.")


class ReplyOut(BaseModel):
    conversation_id: int
    reply: str
    stop_reason: AgentRun.StopReason
    status: Conversation.Status = Field(description="The conversation's current status, also on a replay.")
    run_id: int
    kb_articles: list[KbArticleOut] = Field(
        description="Articles the model was given, best match first. Not proof that the reply used them."
    )
    replayed: bool = Field(
        description="True when this repeats the reply to an earlier request with the same id."
    )


class HandedOffOut(BaseModel):
    id: int
    customer_number: str | None
    handoff_reason: str
    handoff_summary: str
    waiting_since: datetime | None = Field(
        description="When the customer started to wait for a person; null when the operator wrote last."
    )


class HandedOffListOut(BaseModel):
    conversations: list[HandedOffOut]


class StoredMessageOut(BaseModel):
    """A message that was stored without the agent."""

    conversation_id: int
    status: Conversation.Status
    message: MessageOut
    replayed: bool = Field(description="True when an earlier request with the same id stored it.")


class MessageReplayOut(RootModel[ReplyOut | StoredMessageOut]):
    """The agent's reply, or the message that was stored for a person."""


class DraftOut(BaseModel):
    conversation_id: int
    draft: str = Field(description="For the operator to edit and send. Notes in [brackets] are open points.")
    kb_articles: list[KbArticleOut] = Field(description="Articles the model was given, best match first.")
    model: str
    total_tokens: int
    cost_usd: str | None = Field(description="A decimal as text; null when the model has no known price.")
    latency_ms: int


# --- errors ------------------------------------------------------------------------------------


class ChatErrorOut(BaseModel):
    """An error of the chat itself. `error` is stable, `detail` is for people."""

    error: ErrorCode
    detail: str


class DetailOut(BaseModel):
    """An error of the framework: no token, not found, too many messages."""

    detail: str


class InvalidBodyOut(RootModel[dict[str, list[str] | str]]):
    """Messages by field name, or one `detail` when the body is not valid JSON."""


class StartErrorOut(RootModel[ChatErrorOut | InvalidBodyOut]):
    """`unknown_customer`, or what is wrong with the body."""
