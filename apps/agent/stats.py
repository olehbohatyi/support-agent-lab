"""Numbers about one tenant's conversations and agent runs, computed on request (ADR-028).

Eval runs work on their own tenants (``eval-<run id>-<slug>``), so ``for_tenant`` already keeps them
out, and the numbers of other tenants too.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal

from django.db.models import (
    Aggregate,
    Count,
    DateTimeField,
    DecimalField,
    F,
    FloatField,
    OuterRef,
    Q,
    Subquery,
    Sum,
)
from django.db.models.fields.json import KT
from django.db.models.functions import Cast, Extract, TruncDate
from django.utils import timezone

from apps.agent.models import AgentRun
from apps.conversations.models import Conversation, Message
from apps.tenants.models import Tenant

UNFINISHED = "unfinished"  # still running, or the process died


class Percentile(Aggregate):
    """Postgres ``percentile_cont``: unlike an average, one very slow run does not move the median."""

    function = "PERCENTILE_CONT"
    template = "%(function)s(%(fraction)s) WITHIN GROUP (ORDER BY %(expressions)s)%(filter)s"
    output_field = FloatField()

    def __init__(self, expression: str, fraction: float, filter: Q | None = None) -> None:
        super().__init__(expression, fraction=fraction, filter=filter)


@dataclass(frozen=True)
class Day:
    date: date
    conversations: int
    handed_off: int


@dataclass(frozen=True)
class Statistics:
    since: date
    conversations: int
    handed_off: int  # went to a person at least once
    with_person_now: int
    person_wait_seconds: float | None  # median, from the hand-off to the first reply of a person
    runs: int
    stop_reasons: dict[str, int]
    cost_usd: Decimal | None
    runs_without_price: int
    latency_ms_median: float | None
    latency_ms_p95: float | None
    days: list[Day]


def statistics(tenant: Tenant, *, days: int) -> Statistics:
    """The last ``days`` calendar days, today included."""
    since = timezone.localdate() - timedelta(days=days - 1)
    start = timezone.make_aware(datetime.combine(since, time.min))
    conversations = Conversation.objects.for_tenant(tenant).filter(created_at__gte=start)
    runs = AgentRun.objects.for_tenant(tenant).filter(started_at__gte=start)
    # order_by() drops the default ordering, which would otherwise split the groups.
    per_day = {
        row["day"]: Day(row["day"], row["total"], row["to_person"])
        for row in conversations.order_by()
        .annotate(day=TruncDate("created_at"))
        .values("day")
        .annotate(total=Count("pk"), to_person=Count("pk", filter=Q(handed_off_at__isnull=False)))
    }
    reasons = Counter(
        {
            row["stop_reason"] or UNFINISHED: row["total"]
            for row in runs.order_by().values("stop_reason").annotate(total=Count("pk"))
        }
    )
    # Runs without a model call (hand-off rules) take no time and cost nothing: they would only
    # make the waiting time look better.
    with_model = Q(llm_calls__gt=0)
    totals = runs.aggregate(
        total=Count("pk"),
        priced=Count("pk", filter=with_model & Q(cost_usd__isnull=False)),
        unpriced=Count("pk", filter=Q(cost_usd__isnull=True)),
        cost=Sum("cost_usd", default=Decimal(0)),
        # Written next to a run, not by its loop, so it is not part of the run's own cost.
        summaries=Sum(
            Cast(KT("context__summary__cost_usd"), DecimalField(max_digits=12, decimal_places=6)),
            default=Decimal(0),
        ),
        median=Percentile("latency_ms", 0.5, filter=with_model),
        p95=Percentile("latency_ms", 0.95, filter=with_model),
    )
    return Statistics(
        since=since,
        conversations=sum(day.conversations for day in per_day.values()),
        handed_off=sum(day.handed_off for day in per_day.values()),
        with_person_now=conversations.filter(status=Conversation.Status.HANDED_OFF).count(),
        person_wait_seconds=_person_wait(tenant, start),
        runs=totals["total"],
        stop_reasons=dict(reasons.most_common()),
        # Nothing has a price: unknown. A zero would read as "free".
        cost_usd=None
        if totals["unpriced"] and not totals["priced"]
        else totals["cost"] + totals["summaries"],
        runs_without_price=totals["unpriced"],
        latency_ms_median=totals["median"],
        latency_ms_p95=totals["p95"],
        days=[per_day.get(day, Day(day, 0, 0)) for day in (since + timedelta(days=n) for n in range(days))],
    )


def _person_wait(tenant: Tenant, start: datetime) -> float | None:
    first_reply = (
        Message.objects.for_tenant(tenant)
        .filter(
            conversation=OuterRef("pk"),
            role=Message.Role.HUMAN_AGENT,
            created_at__gte=OuterRef("handed_off_at"),
        )
        .order_by("pk")
        .values("created_at")[:1]
    )
    waits = (
        Conversation.objects.for_tenant(tenant)
        .filter(created_at__gte=start, handed_off_at__isnull=False)
        .annotate(answered_at=Subquery(first_reply, output_field=DateTimeField()))
        .filter(answered_at__isnull=False)
        .annotate(wait=Extract(F("answered_at") - F("handed_off_at"), "epoch"))
    )
    median: float | None = waits.aggregate(median=Percentile("wait", 0.5))["median"]
    return median
