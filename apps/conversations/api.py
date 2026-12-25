"""Chat API v1 (ADR-008). Thin views: validate input, call apps.agent.service, shape the output.

Every lookup goes through ``for_tenant(request.auth)``: a conversation of another tenant is a
404, exactly like one that does not exist.
"""

from __future__ import annotations

from typing import Any, cast

from django.conf import settings
from django.db.models import Prefetch
from rest_framework import serializers, status
from rest_framework.exceptions import NotFound
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.throttling import SimpleRateThrottle
from rest_framework.views import APIView

from apps.agent import service
from apps.agent.models import AgentRun, AgentStep
from apps.conversations.models import Conversation, Message
from apps.tenants.models import Tenant

# --- input -------------------------------------------------------------------------------------


class StartConversationIn(serializers.Serializer[Any]):
    customer_number = serializers.CharField(max_length=20, required=False, allow_null=True)


class MessageIn(serializers.Serializer[Any]):
    content = serializers.CharField(max_length=4000, trim_whitespace=True)


# --- output ------------------------------------------------------------------------------------


def _conversation_out(conversation: Conversation) -> dict[str, Any]:
    return {
        "id": conversation.pk,
        "status": conversation.status,
        "customer_number": conversation.customer.customer_number if conversation.customer else None,
        "handoff_reason": conversation.handoff_reason or None,
        "handoff_summary": conversation.handoff_summary or None,
        "created_at": conversation.created_at,
    }


def _kb_articles(run: AgentRun) -> list[dict[str, Any]]:
    """The articles the model was given, best match first. Not proof that the reply used them."""
    # Runs stored before titles were recorded have none.
    return [
        {"title": doc.get("title"), "source_path": doc["source_path"]}
        for doc in run.context.get("kb_docs", [])
    ]


def _run_out(run: AgentRun) -> dict[str, Any]:
    return {
        "id": run.pk,
        "request_id": run.request_id,
        "stop_reason": run.stop_reason or None,
        "prompt_version": run.prompt_version,
        "provider": run.provider,
        "model": run.model,
        "llm_calls": run.llm_calls,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "total_tokens": run.total_tokens,
        "cost_usd": str(run.cost_usd) if run.cost_usd is not None else None,
        "latency_ms": run.latency_ms,
        "started_at": run.started_at,
        "kb_articles": _kb_articles(run),
        # A confirmed write runs in code before the loop starts, so it is not among the steps.
        "confirmation": run.context.get("confirmation"),
        "steps": [
            {"index": s.index, "kind": s.kind, "latency_ms": s.latency_ms, "payload": s.payload}
            for s in run.steps.all()  # prefetched
        ],
    }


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
    return Response({"error": error.code, "detail": str(error)}, status=http_status)


class ConversationsView(APIView):
    def post(self, request: Request) -> Response:
        data = StartConversationIn(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            conversation = service.start_conversation(
                _tenant(request), data.validated_data.get("customer_number")
            )
        except service.UnknownCustomerError as error:
            return _error(error, status.HTTP_400_BAD_REQUEST)
        return Response(_conversation_out(conversation), status=status.HTTP_201_CREATED)


class ConversationDetailView(APIView):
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
        return Response(
            {
                **_conversation_out(conversation),
                "messages": [
                    {"role": m.role, "content": m.content, "created_at": m.created_at} for m in messages
                ],
                "runs": [_run_out(r) for r in runs],
            }
        )


class TenantMessageRateThrottle(SimpleRateThrottle):
    """Each message can cost model tokens: cap them per tenant (AGENT_MESSAGE_RATE, e.g. 30/min).

    Counts live in Django's cache (per process with the default local-memory cache).
    """

    scope = "agent_messages"

    def get_rate(self) -> str:
        return settings.AGENT_MESSAGE_RATE

    def get_cache_key(self, request: Request, view: APIView) -> str:
        return self.cache_format % {"scope": self.scope, "ident": _tenant(request).pk}


class MessagesView(APIView):
    throttle_classes = [TenantMessageRateThrottle]

    def post(self, request: Request, conversation_id: int) -> Response:
        conversation = _get_conversation(request, conversation_id)
        data = MessageIn(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            result = service.post_customer_message(
                _tenant(request),
                conversation,
                data.validated_data["content"],
                request_id=request.request_id,  # type: ignore[attr-defined]  # set by the middleware
                client_request_id=request.client_request_id,  # type: ignore[attr-defined]
            )
        except (
            service.ConversationNotOpenError,
            service.ConversationBusyError,
            service.DuplicateRequestInProgressError,
            service.RequestIdReusedError,
        ) as error:
            return _error(error, status.HTTP_409_CONFLICT)
        except service.AgentNotConfiguredError as error:
            return _error(error, status.HTTP_503_SERVICE_UNAVAILABLE)
        return Response(
            {
                "conversation_id": conversation.pk,
                "reply": result.reply,
                "stop_reason": result.stop_reason,
                # The conversation's current status, also on a replay.
                "status": result.conversation.status,
                "run_id": result.run.pk,
                "kb_articles": _kb_articles(result.run),
                "replayed": result.replayed,
            },
            # A replay returns what the first request returned, but says so.
            status=status.HTTP_200_OK if result.replayed else status.HTTP_201_CREATED,
        )
