"""Chat API v1 (ADR-008). Thin views: validate input, call apps.agent.service, shape the output.

Every lookup goes through ``for_tenant(request.auth)``: a conversation of another tenant is a
404, exactly like one that does not exist.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, cast

from django.conf import settings
from django.db.models import Prefetch
from drf_spectacular.utils import OpenApiExample, OpenApiParameter, OpenApiResponse, extend_schema
from rest_framework import serializers, status
from rest_framework.exceptions import NotFound
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.throttling import SimpleRateThrottle
from rest_framework.views import APIView

from apps.agent import drafts, handover, service, stats
from apps.agent.models import AgentRun, AgentStep
from apps.conversations.models import Conversation, Message
from apps.conversations.schemas import (
    ChatErrorOut,
    ConversationDetailOut,
    ConversationOut,
    DetailOut,
    DraftOut,
    HandedOffListOut,
    HandedOffOut,
    InvalidBodyOut,
    KbArticleOut,
    MessageOut,
    MessageReplayOut,
    ReplyOut,
    RunOut,
    StartErrorOut,
    StatisticsOut,
    StepOut,
    StoredMessageOut,
    SummaryOut,
)
from apps.tenants.models import Tenant

# --- input -------------------------------------------------------------------------------------


class StartConversationIn(serializers.Serializer[Any]):
    customer_number = serializers.CharField(max_length=20, required=False, allow_null=True)


class MessageIn(serializers.Serializer[Any]):
    content = serializers.CharField(max_length=4000, trim_whitespace=True)


# --- output ------------------------------------------------------------------------------------


def _conversation_fields(conversation: Conversation) -> dict[str, Any]:
    return {
        "id": conversation.pk,
        "status": conversation.status,
        "customer_number": conversation.customer.customer_number if conversation.customer else None,
        "handoff_reason": conversation.handoff_reason or None,
        "handoff_summary": conversation.handoff_summary or None,
        "created_at": conversation.created_at,
    }


def _kb_articles(run: AgentRun) -> list[KbArticleOut]:
    return [
        KbArticleOut(title=doc.get("title"), source_path=doc["source_path"])
        for doc in run.context.get("kb_docs", [])
    ]


def _run_out(run: AgentRun) -> RunOut:
    return RunOut(
        id=run.pk,
        request_id=run.request_id,
        stop_reason=run.stop_reason or None,
        prompt_version=run.prompt_version,
        provider=run.provider,
        model=run.model,
        llm_calls=run.llm_calls,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        total_tokens=run.total_tokens,
        cost_usd=str(run.cost_usd) if run.cost_usd is not None else None,
        latency_ms=run.latency_ms,
        started_at=run.started_at,
        kb_articles=_kb_articles(run),
        confirmation=run.context.get("confirmation"),
        summary=SummaryOut(**run.context["summary"]) if run.context.get("summary") else None,
        steps=[
            StepOut(index=s.index, kind=s.kind, latency_ms=s.latency_ms, payload=s.payload)
            for s in run.steps.all()  # prefetched
        ],
    )


# --- views -------------------------------------------------------------------------------------


def _tenant(request: Request) -> Tenant:
    return cast(Tenant, request.auth)  # set by TenantTokenAuthentication


def _get_conversation(request: Request, conversation_id: int) -> Conversation:
    conversation = (
        Conversation.objects.for_tenant(_tenant(request))
        .select_related("customer")
        .filter(pk=conversation_id)
        .first()
    )
    if conversation is None:
        raise NotFound("Conversation not found.")
    return conversation


def _error(error: service.ChatError, http_status: int) -> Response:
    return Response(ChatErrorOut(error=error.code, detail=str(error)).model_dump(), status=http_status)


def _message_out(message: Message) -> MessageOut:
    return MessageOut(role=message.role, content=message.content, created_at=message.created_at)


def _stored(result: handover.StoredMessage, created: int) -> Response:
    body = StoredMessageOut(
        conversation_id=result.conversation.pk,
        status=result.conversation.status,
        message=_message_out(result.message),
        replayed=result.replayed,
    )
    return Response(body.model_dump(), status=status.HTTP_200_OK if result.replayed else created)


_REQUEST_ID = OpenApiParameter(
    "X-Request-ID",
    {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,64}$"},
    OpenApiParameter.HEADER,
    description="A retry with the same id returns the first result; nothing runs or is stored twice.",
)
_NO_TOKEN = OpenApiResponse(DetailOut, "No token, a malformed header or an unknown token.")
_NOT_FOUND = OpenApiResponse(DetailOut, "The conversation does not exist or belongs to another tenant.")


class ConversationsView(APIView):
    @extend_schema(
        summary="Start a conversation",
        description="The channel says who the customer is, not the model. Without `customer_number`, "
        "tools that need a customer ask for it.",
        request={"application/json": StartConversationIn},
        examples=[OpenApiExample("Demo customer", {"customer_number": "SM-1001"}, request_only=True)],
        responses={
            201: OpenApiResponse(ConversationOut, "Started."),
            400: OpenApiResponse(StartErrorOut, "Invalid body, or `unknown_customer` for this tenant."),
            401: _NO_TOKEN,
        },
    )
    def post(self, request: Request) -> Response:
        data = StartConversationIn(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            conversation = service.start_conversation(
                _tenant(request), data.validated_data.get("customer_number")
            )
        except service.UnknownCustomerError as error:
            return _error(error, status.HTTP_400_BAD_REQUEST)
        return Response(
            ConversationOut(**_conversation_fields(conversation)).model_dump(), status=status.HTTP_201_CREATED
        )


class ConversationDetailView(APIView):
    @extend_schema(
        summary="Read a conversation with its trace",
        responses={
            200: OpenApiResponse(ConversationDetailOut, "The dialogue and its trace."),
            401: _NO_TOKEN,
            404: _NOT_FOUND,
        },
    )
    def get(self, request: Request, conversation_id: int) -> Response:
        tenant = _tenant(request)
        conversation = _get_conversation(request, conversation_id)
        messages = Message.objects.for_tenant(tenant).filter(conversation=conversation)
        runs = (
            AgentRun.objects.for_tenant(tenant)
            .filter(conversation=conversation)
            .order_by("started_at", "id")
            .prefetch_related(
                Prefetch("steps", queryset=AgentStep.objects.for_tenant(tenant).order_by("index"))
            )
        )
        detail = ConversationDetailOut(
            **_conversation_fields(conversation),
            messages=[_message_out(m) for m in messages],
            runs=[_run_out(r) for r in runs],
        )
        return Response(detail.model_dump())


class TenantMessageRateThrottle(SimpleRateThrottle):
    """Each message or draft can cost model tokens: cap them per tenant (AGENT_MESSAGE_RATE, e.g. 30/min).

    Both share one counter, because both spend the same money.
    Counts live in Django's cache (per process with the default local-memory cache).
    """

    scope = "agent_messages"

    def get_rate(self) -> str:
        return settings.AGENT_MESSAGE_RATE

    def get_cache_key(self, request: Request, view: APIView) -> str:
        return self.cache_format % {"scope": self.scope, "ident": _tenant(request).pk}


class MessagesView(APIView):
    throttle_classes = [TenantMessageRateThrottle]

    @extend_schema(
        summary="Send a customer message",
        description="Runs the agent and waits for its reply. A change of customer data is not made at once: "
        "`stop_reason` is `awaiting_confirmation` and only an explicit yes as the next message runs it. "
        "While a person has the conversation, the message is stored for them and the agent does not run.",
        parameters=[_REQUEST_ID],
        request={"application/json": MessageIn},
        examples=[
            OpenApiExample(
                "Meter reading", {"content": "Mein Zähler zeigt heute 4711 kWh."}, request_only=True
            )
        ],
        responses={
            201: OpenApiResponse(ReplyOut, "The agent's reply."),
            202: OpenApiResponse(StoredMessageOut, "Stored for the person who has the conversation."),
            200: OpenApiResponse(
                MessageReplayOut, "A retry: the result of the first request, `replayed` is true."
            ),
            400: OpenApiResponse(InvalidBodyOut, "Invalid body."),
            401: _NO_TOKEN,
            404: _NOT_FOUND,
            409: OpenApiResponse(
                ChatErrorOut,
                "`conversation_busy` (another message is running), "
                "`request_in_progress` (same `X-Request-ID` still running), "
                "`request_id_reused` (same id, different message), `not_handed_off` (given back to the "
                "agent in this moment, send it again).",
            ),
            429: OpenApiResponse(DetailOut, "The tenant's message rate limit is reached."),
            503: OpenApiResponse(ChatErrorOut, "`agent_not_configured`: the tenant has no active agent."),
        },
    )
    def post(self, request: Request, conversation_id: int) -> Response:
        conversation = _get_conversation(request, conversation_id)
        data = MessageIn(data=request.data)
        data.is_valid(raise_exception=True)
        text = data.validated_data["content"]
        client_request_id = request.client_request_id  # type: ignore[attr-defined]  # set by the middleware
        try:
            try:
                result = service.post_customer_message(
                    _tenant(request),
                    conversation,
                    text,
                    request_id=request.request_id,  # type: ignore[attr-defined]
                    client_request_id=client_request_id,
                )
            except service.WithPersonError:
                stored = handover.leave_message(
                    _tenant(request), conversation, text, client_request_id=client_request_id
                )
                return _stored(stored, status.HTTP_202_ACCEPTED)
        except (
            service.ConversationBusyError,
            service.DuplicateRequestInProgressError,
            service.RequestIdReusedError,
            handover.NotHandedOffError,  # given back in this very moment: a retry reaches the agent
        ) as error:
            return _error(error, status.HTTP_409_CONFLICT)
        except service.AgentNotConfiguredError as error:
            return _error(error, status.HTTP_503_SERVICE_UNAVAILABLE)
        reply = ReplyOut(
            conversation_id=conversation.pk,
            reply=result.reply,
            stop_reason=result.stop_reason,
            status=result.conversation.status,
            run_id=result.run.pk,
            kb_articles=_kb_articles(result.run),
            replayed=result.replayed,
        )
        return Response(
            reply.model_dump(),
            # A replay returns what the first request returned, but says so.
            status=status.HTTP_200_OK if result.replayed else status.HTTP_201_CREATED,
        )


class SuggestView(APIView):
    throttle_classes = [TenantMessageRateThrottle]

    @extend_schema(
        summary="Draft a reply for the human operator",
        description="Writes a draft from the dialogue and the knowledge base. It works in every status, also "
        "after a hand-off. It runs no tools, stores nothing and sends nothing to the customer.",
        request=None,
        responses={
            200: OpenApiResponse(DraftOut, "The draft."),
            401: _NO_TOKEN,
            404: _NOT_FOUND,
            409: OpenApiResponse(ChatErrorOut, "`nothing_to_answer`: the customer has not written yet."),
            429: OpenApiResponse(DetailOut, "The tenant's rate limit, shared with messages, is reached."),
            502: OpenApiResponse(ChatErrorOut, "`draft_failed`: the model gave no complete draft. Retry."),
            503: OpenApiResponse(ChatErrorOut, "`agent_not_configured`: the tenant has no active agent."),
        },
    )
    def post(self, request: Request, conversation_id: int) -> Response:
        conversation = _get_conversation(request, conversation_id)
        try:
            draft = drafts.draft_reply(
                _tenant(request),
                conversation,
                request_id=request.request_id,  # type: ignore[attr-defined]  # set by the middleware
            )
        except drafts.NothingToAnswerError as error:
            return _error(error, status.HTTP_409_CONFLICT)
        except drafts.DraftFailedError as error:
            return _error(error, status.HTTP_502_BAD_GATEWAY)
        except service.AgentNotConfiguredError as error:
            return _error(error, status.HTTP_503_SERVICE_UNAVAILABLE)
        body = DraftOut(
            conversation_id=conversation.pk,
            draft=draft.text,
            kb_articles=[KbArticleOut(title=h.title, source_path=h.source_path) for h in draft.kb_hits],
            model=draft.model,
            total_tokens=draft.total_tokens,
            cost_usd=str(draft.cost_usd) if draft.cost_usd is not None else None,
            latency_ms=draft.latency_ms,
        )
        return Response(body.model_dump())


class WaitingView(APIView):
    @extend_schema(
        summary="List the conversations that are with a person",
        description="The customer who has waited longest comes first. Conversations in which the operator "
        f"wrote last are at the end. At most {handover.MAX_WAITING}.",
        responses={200: OpenApiResponse(HandedOffListOut, "The list, possibly empty."), 401: _NO_TOKEN},
    )
    def get(self, request: Request) -> Response:
        body = HandedOffListOut(
            conversations=[
                HandedOffOut(
                    id=item.conversation.pk,
                    customer_number=item.conversation.customer.customer_number
                    if item.conversation.customer
                    else None,
                    handoff_reason=item.conversation.handoff_reason,
                    handoff_summary=item.conversation.handoff_summary,
                    waiting_since=item.waiting_since,
                )
                for item in handover.handed_off(_tenant(request))
            ]
        )
        return Response(body.model_dump())


class OperatorReplyView(APIView):
    @extend_schema(
        summary="Answer the customer as a person",
        description="Stores the reply in the dialogue. It works only while the conversation is handed off.",
        parameters=[_REQUEST_ID],
        request={"application/json": MessageIn},
        examples=[
            OpenApiExample("Reply", {"content": "Guten Tag, ich kümmere mich darum."}, request_only=True)
        ],
        responses={
            201: OpenApiResponse(StoredMessageOut, "Stored."),
            200: OpenApiResponse(StoredMessageOut, "A retry: the first reply, `replayed` is true."),
            400: OpenApiResponse(InvalidBodyOut, "Invalid body."),
            401: _NO_TOKEN,
            404: _NOT_FOUND,
            409: OpenApiResponse(
                ChatErrorOut,
                "`not_handed_off`, `conversation_busy` (the agent is still finishing), `request_id_reused`.",
            ),
        },
    )
    def post(self, request: Request, conversation_id: int) -> Response:
        conversation = _get_conversation(request, conversation_id)
        data = MessageIn(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            result = handover.reply(
                _tenant(request),
                conversation,
                data.validated_data["content"],
                client_request_id=request.client_request_id,  # type: ignore[attr-defined]
            )
        except service.ChatError as error:
            return _error(error, status.HTTP_409_CONFLICT)
        return _stored(result, status.HTTP_201_CREATED)


class GiveBackView(APIView):
    @extend_schema(
        summary="Give the conversation back to the agent",
        description="The agent answers the next customer message and knows what the operator wrote.",
        request=None,
        responses={
            200: OpenApiResponse(ConversationOut, "The agent has it again."),
            401: _NO_TOKEN,
            404: _NOT_FOUND,
            409: OpenApiResponse(
                ChatErrorOut,
                "`not_handed_off`, `conversation_busy`, or `customer_waiting`: the last message is not from "
                "the operator, so the customer would get no answer.",
            ),
        },
    )
    def post(self, request: Request, conversation_id: int) -> Response:
        try:
            conversation = handover.give_back(_tenant(request), _get_conversation(request, conversation_id))
        except service.ChatError as error:
            return _error(error, status.HTTP_409_CONFLICT)
        return Response(ConversationOut(**_conversation_fields(conversation)).model_dump())


class PeriodIn(serializers.Serializer[Any]):
    days = serializers.IntegerField(min_value=1, max_value=90, default=30, help_text="Today included.")


class StatisticsView(APIView):
    @extend_schema(
        summary="Statistics of the tenant's conversations and agent runs",
        parameters=[PeriodIn],
        responses={
            200: OpenApiResponse(StatisticsOut, "The numbers of this tenant only."),
            400: OpenApiResponse(InvalidBodyOut, "`days` is not a number from 1 to 90."),
            401: _NO_TOKEN,
        },
    )
    def get(self, request: Request) -> Response:
        period = PeriodIn(data=request.query_params)
        period.is_valid(raise_exception=True)
        numbers = stats.statistics(_tenant(request), days=period.validated_data["days"])
        body = StatisticsOut.model_validate(
            asdict(numbers)
            | {
                "stop_reasons": [{"reason": r, "runs": n} for r, n in numbers.stop_reasons.items()],
                "cost_usd": str(numbers.cost_usd) if numbers.cost_usd is not None else None,
            }
        )
        return Response(body.model_dump())
