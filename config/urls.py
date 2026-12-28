from django.contrib import admin
from django.db import DatabaseError, connection
from django.http import HttpRequest, JsonResponse
from django.urls import path
from django.views.decorators.http import require_GET

from apps.conversations.api import (
    ConversationDetailView,
    ConversationsView,
    GiveBackView,
    MessagesView,
    OperatorReplyView,
    StatisticsView,
    SuggestView,
    WaitingView,
)
from apps.conversations.pages import chat_page, statistics_page
from config.api_docs import schema_view, swagger_view


@require_GET
def health(request: HttpRequest) -> JsonResponse:
    """Liveness + database check. No auth: it exposes no data.

    Returns 503 (not 500) when the database is unreachable, so load balancers and
    orchestrators read it as "not ready" rather than as an application crash.
    """
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
    except DatabaseError:
        return JsonResponse({"status": "error"}, status=503)
    return JsonResponse({"status": "ok"})


urlpatterns = [
    path("admin/", admin.site.urls),
    path("health/", health, name="health"),
    path("chat/", chat_page, name="chat-page"),
    path("statistics/", statistics_page, name="statistics-page"),
    path("api/schema/", schema_view, name="api-schema"),
    path("api/docs/", swagger_view, name="api-docs"),
    path("api/v1/statistics", StatisticsView.as_view(), name="statistics"),
    path("api/v1/conversations", ConversationsView.as_view(), name="conversations"),
    path("api/v1/conversations/waiting", WaitingView.as_view(), name="conversations-waiting"),
    path("api/v1/conversations/<int:conversation_id>", ConversationDetailView.as_view(), name="conversation"),
    path(
        "api/v1/conversations/<int:conversation_id>/messages",
        MessagesView.as_view(),
        name="conversation-messages",
    ),
    path(
        "api/v1/conversations/<int:conversation_id>/suggest",
        SuggestView.as_view(),
        name="conversation-suggest",
    ),
    path(
        "api/v1/conversations/<int:conversation_id>/reply",
        OperatorReplyView.as_view(),
        name="conversation-reply",
    ),
    path(
        "api/v1/conversations/<int:conversation_id>/give-back",
        GiveBackView.as_view(),
        name="conversation-give-back",
    ),
]
