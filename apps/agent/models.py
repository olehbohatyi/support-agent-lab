from django.db import models

from apps.conversations.models import Conversation
from apps.tenants.models import AgentConfig, TenantScopedModel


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


class AgentRun(TenantScopedModel):
    """One pass of the agent loop: from a customer message to a stop reason (PRD M4, M8).

    The run keeps the history it started from (``input_messages``); its steps keep every model
    reply and tool result in order. Together they rebuild the exact transcript
    (see ``apps.agent.trace.reconstruct_messages``).
    """

    class StopReason(models.TextChoices):
        FINAL_ANSWER = "final_answer", "Final answer"
        HANDOFF = "handoff", "Handed off"
        AWAITING_CONFIRMATION = "awaiting_confirmation", "Awaiting confirmation"
        MAX_STEPS = "max_steps", "Max steps reached"
        BUDGET_EXCEEDED = "budget_exceeded", "Token budget exceeded"
        ERROR = "error", "Error"

    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="agent_runs")
    # PROTECT: a config that produced runs is history; deactivate it instead of deleting.
    agent_config = models.ForeignKey(
        AgentConfig, on_delete=models.PROTECT, null=True, blank=True, related_name="+"
    )
    request_id = models.CharField(max_length=64, db_index=True)
    prompt_version = models.CharField(max_length=20, blank=True)
    provider = models.CharField(max_length=20)
    model = models.CharField(max_length=100)
    max_steps = models.PositiveSmallIntegerField()
    token_budget = models.PositiveIntegerField()
    input_messages = models.JSONField(default=list)
    # The system prompt the model got (agent prompt + rules + customer + KB articles) and how the
    # context was built (KB docs shown, history messages dropped, token estimate).
    system_prompt = models.TextField(blank=True)
    context = models.JSONField(default=dict, blank=True)

    # Filled when the run finishes. Empty stop_reason = still running (or the process died).
    stop_reason = models.CharField(max_length=30, choices=StopReason, blank=True)
    error = models.TextField(blank=True)
    # What the customer was shown (the model's answer or a fallback); replayed on a retried request.
    reply = models.TextField(blank=True)
    llm_calls = models.PositiveSmallIntegerField(default=0)
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    cache_read_input_tokens = models.PositiveIntegerField(default=0)
    cache_creation_input_tokens = models.PositiveIntegerField(default=0)
    total_tokens = models.PositiveIntegerField(default=0)
    # Null when the model has no known price (e.g. the fake model).
    cost_usd = models.DecimalField(max_digits=12, decimal_places=6, null=True, blank=True)
    latency_ms = models.PositiveIntegerField(default=0)
    started_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]
        indexes = [models.Index(fields=["tenant", "conversation", "-started_at"], name="agent_run_latest")]

    def __str__(self) -> str:
        return f"Run {self.pk} ({self.stop_reason or 'running'})"


class AgentStep(TenantScopedModel):
    """One trace entry of a run, numbered from 0 in the order it happened."""

    class Kind(models.TextChoices):
        LLM_CALL = "llm_call", "LLM call"
        TOOL_CALL = "tool_call", "Tool call"
        TOOL_RESULT = "tool_result", "Tool result"
        ERROR = "error", "Error"

    run = models.ForeignKey(AgentRun, on_delete=models.CASCADE, related_name="steps")
    index = models.PositiveSmallIntegerField()
    kind = models.CharField(max_length=20, choices=Kind)
    # llm_call: the assistant message (incl. provider state), stop reason and usage;
    # tool_call: name, call id, arguments; tool_result: the tool message and ok/replayed flags.
    payload = models.JSONField(default=dict)
    latency_ms = models.PositiveIntegerField(default=0)
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["run_id", "index"]
        constraints = [models.UniqueConstraint(fields=["run", "index"], name="uniq_agent_step_index")]

    def __str__(self) -> str:
        return f"{self.run_id}#{self.index} {self.kind}"
