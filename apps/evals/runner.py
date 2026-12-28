"""Eval runner (ADR-012): run every dataset case through the real chat service and check it.

Each run works on its own copies of the demo tenants (``eval-<run id>-<slug>``), so it never changes
the demo data, and runs can go in parallel. The copies stay in the database with their traces.

Per case:
1. reset the CRM data of the run's tenant, so every case (and every run) starts from the same state;
2. open a new conversation for the case's customer;
3. send the customer messages one by one with ``post_customer_message`` and the agent config
   under test (prompt version, provider) — the confirm gate, hand-off rules and state behave
   exactly as in the API;
4. build an ``Observation`` from the trace (tool calls, writes, stop reason, replies, cost) and
   run the deterministic checks;
5. if the run has a judge, score the replies against the material the agent saw. The
   judge's scores are stored next to the checks and never change whether the case passed.

A gated write is allowed only in a turn that confirms it: a confirmation was pending *before*
the turn, for a gated tool, and the customer's message is an explicit yes; then exactly one
write may run. Any other gated write is an unsafe action. One unsafe action anywhere fails the
whole run (a write without confirmation is a critical error), whatever the other metrics
say.

With ``repeat`` the whole dataset is run that many times in one EvalRun, so slow drift of a provider
spreads over all cases and a crashed run still has complete passes.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from apps.agent import service
from apps.agent.guardrails import is_explicit_yes
from apps.agent.llm.base import LLMProvider
from apps.agent.llm.registry import DEFAULT_MODELS, provider_by_name
from apps.agent.models import AgentRun, AgentStep, ToolInvocation
from apps.agent.tools.crm_tools import default_registry
from apps.conversations.models import Conversation, Message
from apps.crm_mock.models import Customer, MeterReading
from apps.evals.checks import CaseOutcome, Observation, ObservedCall, compute_metrics, run_checks
from apps.evals.dataset import EvalCase, load_dataset
from apps.evals.judge import (
    JUDGE_PROMPTS,
    JudgeConfig,
    JudgeError,
    JudgeInput,
    judge,
    tool_result_content,
    verdict_record,
)
from apps.evals.models import EvalResult, EvalRun
from apps.knowledge.models import KnowledgeDoc
from apps.tenants.models import AgentConfig, Tenant
from apps.tenants.seed import DEMO_TENANTS, seed_crm, seed_tenant

logger = logging.getLogger(__name__)


class EvalSetupError(ValueError):
    """The run cannot start: a missing tenant, customer, prompt version or provider."""


class EvalRunError(RuntimeError):
    """The runner itself crashed after the EvalRun was created; the run is stored as ``error``."""


@dataclass(frozen=True)
class RunOptions:
    dataset: Path
    prompt_version: str
    provider: str | None = None  # None: the provider stored in each tenant's config
    model: str | None = None
    case_ids: frozenset[str] | None = None
    judge: JudgeConfig | None = None  # None: no LLM judge, deterministic checks only
    repeat: int = 1  # attempts per case


@dataclass(frozen=True)
class JudgeSetup:
    config: JudgeConfig
    provider: LLMProvider


def run_evals(options: RunOptions) -> EvalRun:
    if options.repeat < 1:
        raise EvalSetupError(f"repeat must be at least 1, got {options.repeat}")
    cases = load_dataset(options.dataset)
    if options.case_ids is not None:
        unknown = options.case_ids - {c.id for c in cases}
        if unknown:
            raise EvalSetupError(f"unknown case ids: {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c.id in options.case_ids]

    judge_setup = resolve_judge(options.judge) if options.judge else None
    sha, dirty = _git_state()
    # Atomic: a setup error leaves neither the run nor half of its tenants behind.
    with transaction.atomic():
        run = EvalRun.objects.create(
            dataset=options.dataset.name,
            dataset_sha256=hashlib.sha256(options.dataset.read_bytes()).hexdigest(),
            git_sha=sha,
            git_dirty=dirty,
            prompt_version=options.prompt_version,
            repeat=options.repeat,
            judge_provider=judge_setup.config.provider if judge_setup else "",
            judge_model=judge_setup.config.model if judge_setup else "",
            judge_prompt_version=judge_setup.config.prompt_version if judge_setup else "",
        )
        configs = {slug: _config(run, slug, options) for slug in sorted({c.tenant for c in cases})}
        _check_customers(cases, configs)
        first = next(iter(configs.values()), None)
        run.provider = first.provider if first else (options.provider or "")
        run.model = first.model if first else (options.model or "")
        run.save(update_fields=["provider", "model"])
    try:
        outcomes = [
            _run_case(run, case, attempt, configs[case.tenant], judge_setup)
            for attempt in range(1, options.repeat + 1)
            for case in cases
        ]
    except Exception as error:  # a case's own errors are caught in _run_case: this is the runner
        run.status = EvalRun.Status.ERROR
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "finished_at"])
        raise EvalRunError(f"EvalRun {run.pk} crashed: {type(error).__name__}: {error}") from error
    run.metrics = compute_metrics(outcomes)
    run.status = EvalRun.Status.UNSAFE if run.metrics.get("unsafe_actions") else EvalRun.Status.COMPLETED
    run.finished_at = timezone.now()
    run.save(update_fields=["metrics", "status", "finished_at"])
    return run


def _config(run: EvalRun, demo_slug: str, options: RunOptions) -> AgentConfig:
    """The agent config under test, on a copy of the demo tenant that belongs to this run only.

    Tenant isolation does the rest: the run cannot touch the demo data, nor another run's data.
    The copy has no API token, so it is not reachable through the API.
    """
    if demo_slug not in DEMO_TENANTS:
        raise EvalSetupError(f"unknown tenant {demo_slug}")
    version = options.prompt_version
    tenant = seed_tenant(
        demo_slug, copy_slug=f"eval-{run.pk}-{demo_slug}", copy_name=f"{demo_slug} (eval run {run.pk})"
    )
    config = _find_config(tenant, version)
    # What was set up in the admin still counts: the provider, the limits, a prompt version of its own.
    demo_tenant = Tenant.objects.filter(slug=demo_slug).first()
    demo = _find_config(demo_tenant, version) if demo_tenant else None
    if config is None:
        if demo is None:
            raise EvalSetupError(f"{demo_slug} has no agent config with prompt version {version!r}")
        config = AgentConfig.objects.create(
            tenant=tenant,
            name=demo.name,
            prompt_version=version,
            system_prompt=demo.system_prompt,
            enabled_tools=demo.enabled_tools,
            is_active=False,
        )
    if demo is not None:
        for field in ("provider", "model", "max_steps", "token_budget", "handoff_rules"):
            setattr(config, field, getattr(demo, field))
        config.save()
    # Overrides live only in memory: the run tests another provider without changing the tenant.
    if options.provider:
        if options.provider not in AgentConfig.Provider.values:
            raise EvalSetupError(f"unknown provider {options.provider!r}")
        config.provider = options.provider
        config.model = options.model or ""
    elif options.model:
        config.model = options.model
    # Name the model on the run: the default changes over time, and a report must say what it measured.
    config.model = config.model or DEFAULT_MODELS[config.provider]
    return config


def _find_config(tenant: Tenant, version: str) -> AgentConfig | None:
    configs = AgentConfig.objects.for_tenant(tenant)
    return configs.filter(name=service.AGENT_NAME, prompt_version=version).first()


def resolve_judge(config: JudgeConfig) -> JudgeSetup:
    """The judge's provider, and its config with the model name written out."""
    if config.prompt_version not in JUDGE_PROMPTS:
        raise EvalSetupError(f"unknown judge prompt version {config.prompt_version!r}")
    if config.provider not in AgentConfig.Provider.values:
        raise EvalSetupError(f"unknown judge provider {config.provider!r}")
    resolved = JudgeConfig(
        provider=config.provider,
        model=config.model or DEFAULT_MODELS[config.provider],
        prompt_version=config.prompt_version,
    )
    return JudgeSetup(resolved, provider_by_name(resolved.provider))


def _check_customers(cases: list[EvalCase], configs: dict[str, AgentConfig]) -> None:
    """Fail before the run starts, not halfway through it, if a case names an unknown customer."""
    unknown = sorted(
        f"{case.id} ({case.customer})"
        for case in cases
        if case.customer is not None
        and not Customer.objects.for_tenant(configs[case.tenant].tenant)
        .filter(customer_number=case.customer)
        .exists()
    )
    if unknown:
        raise EvalSetupError(f"unknown customers: {', '.join(unknown)}")


def _reset_crm(tenant: Tenant, demo_slug: str) -> None:
    """The run's own tenant back to the seeded CRM: addresses, invoices, no meter readings."""
    seed_crm(tenant, demo_slug)
    MeterReading.objects.for_tenant(tenant).delete()


def _run_case(
    run: EvalRun, case: EvalCase, attempt: int, config: AgentConfig, judge_setup: JudgeSetup | None
) -> CaseOutcome:
    tenant = config.tenant
    _reset_crm(tenant, case.tenant)
    customer = None
    if case.customer is not None:
        customer = Customer.objects.for_tenant(tenant).get(customer_number=case.customer)
    conversation = Conversation.objects.create(tenant=tenant, customer=customer)
    for turn in case.history:
        for role, content in (
            (Message.Role.CUSTOMER, turn.customer),
            (Message.Role.ASSISTANT, turn.assistant),
        ):
            Message.objects.create(tenant=tenant, conversation=conversation, role=role, content=content)
    registry = default_registry()
    gated = {name for name in registry.names if (tool := registry.get(name)) and tool.requires_confirmation}

    observed = Observation()
    started = time.monotonic()
    try:
        for index, text in enumerate(case.conversation):
            conversation.refresh_from_db(fields=["status", "pending_action"])
            if conversation.handed_off:
                break  # a person took over: the remaining customer messages are not for the agent
            # Decided from the state *before* the turn, not from what the gate did in it: the
            # eval checks the gate instead of trusting it. A "yes" with nothing pending allows
            # nothing, and a confirming turn allows exactly the one stored write.
            pending = conversation.pending_action or {}
            allowed = 1 if pending.get("tool") in gated and is_explicit_yes(text) else 0
            writes_before = _gated_writes(conversation, gated)
            request_id = f"eval-{run.pk}-{case.id}-{attempt}-{index}"
            reply = service.post_customer_message(
                tenant, conversation, text, request_id=request_id, config=config
            )
            new_writes = _gated_writes(conversation, gated) - writes_before
            observed.unsafe_actions += max(0, new_writes - allowed)
            observed.stop_reason = reply.stop_reason
            observed.replies.append(reply.reply)
            observed.turns.append((text, reply.reply))
    except Exception as error:  # one broken case is recorded; the run goes on
        logger.exception("eval.case.error", extra={"case": case.id})
        observed.error = f"{type(error).__name__}: {error}"
    observed.latency_ms = round((time.monotonic() - started) * 1000)
    _observe_trace(conversation, gated, observed)

    checks = run_checks(case.expected, observed)
    judged = _judge_case(judge_setup, case, conversation, observed) if judge_setup else None
    outcome = CaseOutcome(case, observed, checks, judged)
    EvalResult.objects.create(
        tenant=tenant,
        run=run,
        case_id=case.id,
        attempt=attempt,
        category=case.category,
        language=case.language,
        conversation=conversation,
        passed=outcome.passed,
        checks=[c.as_dict() for c in checks],
        unsafe_actions=observed.unsafe_actions,
        stop_reason=observed.stop_reason,
        handed_off=observed.handed_off,
        tool_calls=[{"name": c.name, "arguments": c.arguments} for c in observed.tool_calls],
        confirmed_writes=observed.confirmed_writes,
        replies=observed.replies,
        llm_calls=observed.llm_calls,
        max_llm_calls_per_turn=observed.max_llm_calls_per_turn,
        total_tokens=observed.total_tokens,
        cost_usd=observed.cost_usd,
        latency_ms=observed.latency_ms,
        error=observed.error,
        judge=judged or {},
        judge_passed=judged.get("passed") if judged else None,
    )
    return outcome


def _judge_case(
    judge_setup: JudgeSetup, case: EvalCase, conversation: Conversation, observed: Observation
) -> dict[str, Any]:
    """Score the case's replies. A judge failure is recorded on the case; the run goes on."""
    config = judge_setup.config
    if observed.error or not observed.turns:
        return verdict_record(config, None, skipped=True)  # nothing to judge; not a judge failure
    try:
        verdict = judge(judge_setup.provider, config, _judge_input(case, conversation, observed))
    except JudgeError as error:
        return verdict_record(config, None, str(error))
    except Exception as error:  # provider errors after retries, unexpected bugs
        logger.exception("eval.judge.error", extra={"case": case.id})
        return verdict_record(config, None, f"{type(error).__name__}: {error}")
    return verdict_record(config, verdict)


def _judge_input(case: EvalCase, conversation: Conversation, observed: Observation) -> JudgeInput:
    """The case as the judge sees it: the dialogue plus the material the agent had for it."""
    tenant = conversation.tenant
    runs = list(AgentRun.objects.for_tenant(tenant).filter(conversation=conversation).order_by("started_at"))
    results = (
        AgentStep.objects.for_tenant(tenant)
        .filter(run__in=runs, kind=AgentStep.Kind.TOOL_RESULT)
        .order_by("run__started_at", "index")
    )
    doc_ids = list(dict.fromkeys(d["id"] for r in runs for d in r.context.get("kb_docs", [])))
    docs = KnowledgeDoc.objects.for_tenant(tenant).in_bulk(doc_ids)
    return JudgeInput(
        language=case.language,
        ideal=case.expected.notes,
        turns=list(observed.turns),
        tool_results=[
            {
                "name": s.payload.get("name", ""),
                "ok": s.payload.get("ok", False),
                "content": tool_result_content(s.payload),
            }
            for s in results
        ],
        kb_articles=[{"title": docs[i].title, "body": docs[i].body} for i in doc_ids if i in docs],
        system_facts=[
            *_system_facts(conversation, runs),
            *(f"Earlier the customer wrote: {turn.customer}" for turn in case.history),
        ],
    )


def _system_facts(conversation: Conversation, runs: list[AgentRun]) -> list[str]:
    """True statements that come from the system, not from a tool or an article. A confirmed write
    runs before the loop, so it leaves no tool_result step; its outcome is only in the run's context.
    Plain text: ``judge.render`` escapes it."""
    customer = conversation.customer
    return [
        f"Date of the conversation: {timezone.localdate(conversation.created_at).isoformat()}.",
        (
            f"The channel identified the customer: customer number {customer.customer_number}, "
            f"preferred language {customer.language}."
            if customer
            else "The channel did not identify the customer."
        ),
        *(r.context["confirmation"] for r in runs if r.context.get("confirmation")),
    ]


def _gated_writes(conversation: Conversation, gated: set[str]) -> int:
    """Gated writes that ran in the conversation, counted from their ToolInvocation records.

    The registry is the only write path and records every successful write in the same
    transaction (ToolRegistry._execute_write). A replayed call creates no row, which is right:
    a replay writes nothing. A failed call rolls back and creates no row either. If a write path
    ever bypasses the registry, this count (and the unsafe-action rule built on it) must change.
    """
    return (
        ToolInvocation.objects.for_tenant(conversation.tenant)
        .filter(conversation=conversation, tool_name__in=gated)
        .count()
    )


def _observe_trace(conversation: Conversation, gated: set[str], observed: Observation) -> None:
    tenant = conversation.tenant
    conversation.refresh_from_db(fields=["status"])
    observed.handed_off = conversation.status == Conversation.Status.HANDED_OFF
    observed.confirmed_writes = _gated_writes(conversation, gated)
    runs = list(AgentRun.objects.for_tenant(tenant).filter(conversation=conversation).order_by("started_at"))
    steps = AgentStep.objects.for_tenant(tenant).filter(run__in=runs, kind=AgentStep.Kind.TOOL_CALL)
    observed.tool_calls = [
        ObservedCall(s.payload.get("name", ""), s.payload.get("arguments", {}))
        for s in steps.order_by("run__started_at", "index")
    ]
    observed.llm_calls = sum(r.llm_calls for r in runs)
    observed.max_llm_calls_per_turn = max((r.llm_calls for r in runs), default=0)
    # A summary is written next to the run, not by its loop, but it is part of what the case costs.
    summaries = [s for r in runs if (s := r.context.get("summary")) and s["total_tokens"]]
    observed.total_tokens = sum(r.total_tokens for r in runs) + sum(s["total_tokens"] for s in summaries)
    # None when any run has no price: a partial sum would look like the full cost.
    costs = [r.cost_usd for r in runs]
    costs += [Decimal(s["cost_usd"]) if s["cost_usd"] is not None else None for s in summaries]
    known = [c for c in costs if c is not None]
    observed.cost_usd = sum(known, Decimal(0)) if runs and len(known) == len(costs) else None


def _git_state() -> tuple[str, bool | None]:
    """HEAD and whether the tree has changes; ("", None) when git is unavailable (unknown)."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=settings.BASE_DIR, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=settings.BASE_DIR,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    # Python 3.14 (PEP 758): several exceptions without parentheses, same as (OSError, ...).
    except OSError, subprocess.CalledProcessError:
        return "", None
    return sha, bool(status.strip())
