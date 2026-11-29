from django.db import models

from apps.conversations.models import Conversation
from apps.tenants.models import TenantScopedModel


class ToolInvocation(TenantScopedModel):
    """One executed write tool call, stored so a retried call returns the same result.

    The idempotency key is a hash of (conversation, tool, canonical arguments). If the model
    repeats the call — after a timeout, a retry, or a loop — the stored result is returned and
    nothing is written twice.
    """

    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="tool_invocations")
    tool_name = models.CharField(max_length=100)
    idempotency_key = models.CharField(max_length=64)
    arguments = models.JSONField()
    result = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.UniqueConstraint(fields=["tenant", "idempotency_key"], name="uniq_tool_idempotency_key"),
        ]

    def __str__(self) -> str:
        return f"{self.tool_name} ({self.idempotency_key[:8]})"
