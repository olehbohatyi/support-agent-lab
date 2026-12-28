from django.db import models
from django.utils import timezone

from apps.crm_mock.models import Customer
from apps.tenants.models import TenantScopedModel


class Conversation(TenantScopedModel):
    class Status(models.TextChoices):
        OPEN = "open", "Open"
        # A write tool is waiting for the customer's explicit "yes" (the confirm gate).
        AWAITING_CONFIRMATION = "awaiting_confirmation", "Awaiting confirmation"
        HANDED_OFF = "handed_off", "Handed off to a human"

    customer = models.ForeignKey(
        Customer, on_delete=models.SET_NULL, null=True, blank=True, related_name="conversations"
    )
    status = models.CharField(max_length=30, choices=Status, default=Status.OPEN)
    # Filled by the handoff_to_human tool for the human agent who takes over.
    handoff_reason = models.CharField(max_length=30, blank=True)
    handoff_summary = models.TextField(blank=True)
    # The latest hand-off. It stays after the conversation is given back to the agent.
    handed_off_at = models.DateTimeField(null=True, blank=True)
    # Confirm gate: the write the model asked for, waiting for the customer's explicit yes
    # ({"tool", "arguments", "question", "requested_at"}). Set and cleared by apps.agent.guardrails.
    pending_action = models.JSONField(null=True, blank=True)
    # What the messages up to ``summary_until`` said, once they no longer fit into the context
    # (apps.agent.summary). Written by a model from customer text: data, never instructions.
    summary = models.TextField(blank=True)
    summary_until = models.PositiveBigIntegerField(null=True, blank=True)
    # The request currently being processed (one at a time per conversation, see agent.service).
    active_request_id = models.CharField(max_length=64, blank=True)
    active_since = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Conversation {self.pk} ({self.status})"

    @property
    def handed_off(self) -> bool:
        return self.status == self.Status.HANDED_OFF

    def hand_off(self, *, reason: str, summary: str) -> None:
        """A person takes over. Nothing waits for the customer's yes any more."""
        self.pending_action = None
        self.status = self.Status.HANDED_OFF
        self.handoff_reason = reason
        self.handoff_summary = summary
        self.handed_off_at = timezone.now()
        self.save(
            update_fields=[
                "pending_action",
                "status",
                "handoff_reason",
                "handoff_summary",
                "handed_off_at",
                "updated_at",
            ]
        )


class Message(TenantScopedModel):
    """One turn of the conversation. ``tenant`` is repeated so messages can be scoped directly."""

    class Role(models.TextChoices):
        CUSTOMER = "customer", "Customer"
        ASSISTANT = "assistant", "Assistant"
        HUMAN_AGENT = "human_agent", "Human agent"

    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="messages")
    role = models.CharField(max_length=20, choices=Role)
    content = models.TextField()
    # The client's X-Request-ID of a message stored without an agent run, to recognize a retry.
    # Messages of a run have it on the run.
    request_id = models.CharField(max_length=64, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        # "conversation_id", not "conversation": a FK name sorts by Conversation's ordering via a join.
        ordering = ["conversation_id", "created_at", "id"]

    def __str__(self) -> str:
        return f"{self.role}: {self.content[:40]}"
