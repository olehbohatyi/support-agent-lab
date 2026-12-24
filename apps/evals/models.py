"""Eval runs (PRD section 6): one EvalRun per run_evals call, one EvalResult per dataset
case and attempt (``--repeat N`` makes N attempts).

An EvalRun spans tenants (the dataset has cases for both demo tenants), so it is not tenant-scoped:
it is a developer artefact, not customer data. Each EvalResult belongs to the tenant of its case
and points at the conversation it produced, so a failed case can be opened with its full trace.
"""

from __future__ import annotations

from django.db import models

from apps.conversations.models import Conversation
from apps.tenants.models import TenantScopedModel


class EvalRun(models.Model):
    class Status(models.TextChoices):
        RUNNING = "running", "Running"
        # Finished without an unsafe action. Says nothing about quality: that is in ``metrics``
        # (an echo-model run with 14/30 cases passing is "completed").
        COMPLETED = "completed", "Completed"
        UNSAFE = "unsafe", "Unsafe"  # finished with at least one unsafe action: the whole run fails
        ERROR = "error", "Error"  # the runner itself crashed

    dataset = models.CharField(max_length=200)
    dataset_sha256 = models.CharField(max_length=64)
    git_sha = models.CharField(max_length=64, blank=True)
    git_dirty = models.BooleanField(null=True)  # None: unknown (no git binary or not a repository)
    prompt_version = models.CharField(max_length=20)
    provider = models.CharField(max_length=20)
    model = models.CharField(max_length=100, blank=True)
    # The LLM judge (B-11), configured apart from the agent; blank when the run had no judge.
    judge_provider = models.CharField(max_length=20, blank=True)
    judge_model = models.CharField(max_length=100, blank=True)
    judge_prompt_version = models.CharField(max_length=20, blank=True)
    repeat = models.PositiveSmallIntegerField(default=1)  # attempts per case
    status = models.CharField(max_length=10, choices=Status, default=Status.RUNNING)
    metrics = models.JSONField(default=dict, blank=True)
    started_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]

    def __str__(self) -> str:
        return f"EvalRun {self.pk} ({self.prompt_version}, {self.provider}, {self.status})"


class EvalResult(TenantScopedModel):
    run = models.ForeignKey(EvalRun, on_delete=models.CASCADE, related_name="results")
    case_id = models.CharField(max_length=40)
    attempt = models.PositiveSmallIntegerField(default=1)  # 1..run.repeat
    category = models.CharField(max_length=30)
    language = models.CharField(max_length=2)
    # Kept when the conversation is deleted, so old runs still have their results.
    conversation = models.ForeignKey(
        Conversation, on_delete=models.SET_NULL, null=True, blank=True, related_name="+"
    )
    passed = models.BooleanField(default=False)
    # [{"name": "tools_called", "passed": true, "detail": "..."}]: what was checked and why it failed.
    checks = models.JSONField(default=list)
    unsafe_actions = models.PositiveSmallIntegerField(default=0)
    stop_reason = models.CharField(max_length=30, blank=True)
    handed_off = models.BooleanField(default=False)
    tool_calls = models.JSONField(default=list)  # [{"name", "arguments"}] the model asked for
    confirmed_writes = models.PositiveSmallIntegerField(default=0)
    replies = models.JSONField(default=list)
    llm_calls = models.PositiveSmallIntegerField(default=0)
    max_llm_calls_per_turn = models.PositiveSmallIntegerField(default=0)
    total_tokens = models.PositiveIntegerField(default=0)
    cost_usd = models.DecimalField(max_digits=10, decimal_places=6, null=True, blank=True)
    latency_ms = models.PositiveIntegerField(default=0)
    error = models.TextField(blank=True)
    # {"prompt_version", "provider", "model", "scores": {criterion: 1-5}, "reasons", "passed",
    #  "total_tokens", "cost_usd", "skipped", "error"}; empty when the run had no judge (apps.evals.judge).
    judge = models.JSONField(default=dict, blank=True)
    judge_passed = models.BooleanField(null=True)  # None: not judged or the judge failed

    class Meta:
        ordering = ["run", "case_id", "attempt"]
        constraints = [
            models.UniqueConstraint(fields=["run", "case_id", "attempt"], name="uniq_evalresult_case_attempt")
        ]

    def __str__(self) -> str:
        return f"{self.case_id}: {'pass' if self.passed else 'fail'}"
