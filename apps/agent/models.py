from django.db import models

from apps.conversations.models import Conversation
from apps.tenants.models import TenantScopedModel


class ToolInvocation(TenantScopedModel):
    """One executed write tool call, stored so a repeated call returns the same result.

    The idempotency key is a hash of (conversation, tool, canonical arguments). The registry
    replays a stored result only when it is the latest write of that tool in the conversation
    (see ToolRegistry._execute_write), so the key is indexed, not unique.
    """

    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="tool_invocations")
    tool_name = models.CharField(max_length=100)
    idempotency_key = models.CharField(max_length=64)
    arguments = models.JSONField()
    result = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(
                fields=["tenant", "conversation", "tool_name", "-created_at"], name="tool_invocation_latest"
            ),
        ]

    def __str__(self) -> str:
        return f"{self.tool_name} ({self.idempotency_key[:8]})"
