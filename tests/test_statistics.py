"""B-51: the statistics count one tenant's own work and never pass an unknown cost off as zero."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from decimal import Decimal
from io import StringIO
from typing import Any

import pytest
from django.core.management import call_command
from django.utils import timezone
from rest_framework.test import APIClient

from apps.agent.models import AgentRun
from apps.conversations.models import Conversation, Message
from apps.tenants.auth import issue_token
from apps.tenants.models import Tenant
from apps.tenants.seed import seed_demo
from tests.openapi import DocumentedClient

URL = "/api/v1/statistics"


@pytest.fixture
def tenant(db: None) -> Tenant:
    seed_demo()
    return Tenant.objects.get(slug="stadtwerke-musterstadt")


def client_of(tenant: Tenant) -> APIClient:
    client = DocumentedClient()
    client.credentials(HTTP_AUTHORIZATION=f"Bearer {issue_token(tenant)}")
    return client


def numbers(tenant: Tenant, **query: int) -> dict[str, Any]:
    response = client_of(tenant).get(URL, query)
    assert response.status_code == 200
    return dict(response.json())


def conversation(tenant: Tenant, *, days_ago: int = 0, handed_off: bool = False) -> Conversation:
    created = Conversation.objects.create(tenant=tenant)
    if handed_off:
        created.hand_off(reason="legal", summary="A test.")
    Conversation.objects.filter(pk=created.pk).update(created_at=timezone.now() - timedelta(days=days_ago))
    return created


def run(
    of: Conversation,
    *,
    cost: str | None = "0.01",
    latency_ms: int = 1000,
    llm_calls: int = 1,
    stop: str = AgentRun.StopReason.FINAL_ANSWER,
    context: dict[str, Any] | None = None,
) -> AgentRun:
    return AgentRun.objects.create(
        tenant=of.tenant,
        conversation=of,
        request_id="r",
        provider="fake",
        model="m",
        max_steps=6,
        token_budget=1000,
        stop_reason=stop,
        llm_calls=llm_calls,
        cost_usd=Decimal(cost) if cost else None,
        latency_ms=latency_ms,
        context=context or {},
    )


def test_an_empty_tenant_has_no_numbers_instead_of_errors(tenant: Tenant) -> None:
    body = numbers(tenant, days=7)
    assert (body["conversations"], body["runs"], body["stop_reasons"]) == (0, 0, [])
    assert body["latency_ms_median"] is body["person_wait_seconds"] is None
    assert len(body["days"]) == 7 and body["days"][-1]["date"] == timezone.localdate().isoformat()


def test_conversations_are_counted_by_day_and_hand_off(tenant: Tenant) -> None:
    conversation(tenant)
    returned = conversation(tenant, handed_off=True)
    Conversation.objects.filter(pk=returned.pk).update(status=Conversation.Status.OPEN)
    conversation(tenant, days_ago=2, handed_off=True)
    conversation(tenant, days_ago=10)

    body = numbers(tenant, days=7)
    # A conversation that came back from a person still counts as handed off.
    assert (body["conversations"], body["handed_off"], body["with_person_now"]) == (3, 2, 1)
    assert [(d["conversations"], d["handed_off"]) for d in body["days"]][-3:] == [(1, 1), (0, 0), (2, 1)]
    assert numbers(tenant)["conversations"] == 4


def test_the_latency_ignores_runs_without_a_model(tenant: Tenant) -> None:
    chat = conversation(tenant)
    for latency in (1000, 2000, 9000):
        run(chat, latency_ms=latency)
    run(chat, latency_ms=0, llm_calls=0, cost="0", stop=AgentRun.StopReason.HANDOFF)
    run(chat, latency_ms=0, llm_calls=0, cost=None, stop="")

    body = numbers(tenant)
    assert body["latency_ms_median"] == 2000 and 2000 < body["latency_ms_p95"] <= 9000
    assert body["stop_reasons"][0] == {"reason": "final_answer", "runs": 3}
    assert {r["reason"]: r["runs"] for r in body["stop_reasons"]} == {
        "final_answer": 3,
        "handoff": 1,
        "unfinished": 1,
    }


def test_an_unknown_cost_is_not_zero(tenant: Tenant) -> None:
    chat = conversation(tenant)
    run(chat, cost=None)
    run(chat, cost="0", llm_calls=0, stop=AgentRun.StopReason.HANDOFF)  # a rule: really free
    body = numbers(tenant)
    assert (body["cost_usd"], body["runs_without_price"]) == (None, 1)

    run(chat, cost="0.02", context={"summary": {"total_tokens": 9, "cost_usd": "0.005"}})
    run(chat, cost="0.01", context={"summary": {"total_tokens": 0, "cost_usd": None}})
    body = numbers(tenant)
    assert (Decimal(body["cost_usd"]), body["runs_without_price"]) == (Decimal("0.035"), 1)


def test_the_wait_for_a_person_is_the_median_to_the_first_reply(tenant: Tenant) -> None:
    for minutes in (1, 5, 60):
        chat = conversation(tenant, handed_off=True)
        assert chat.handed_off_at is not None
        for later in (minutes, minutes + 30):
            reply = Message.objects.create(tenant=tenant, conversation=chat, role="human_agent", content="x")
            Message.objects.filter(pk=reply.pk).update(
                created_at=chat.handed_off_at + timedelta(minutes=later)
            )
    conversation(tenant, handed_off=True)  # nobody has answered yet

    assert numbers(tenant)["person_wait_seconds"] == 300


def test_other_tenants_and_eval_runs_are_left_out(tenant: Tenant) -> None:
    run(conversation(Tenant.objects.get(slug="beispiel-energie")))
    call_command("run_evals", "--prompt", "v2", "--cases", "faq-01", stdout=StringIO())
    assert AgentRun.objects.count() > 1

    body = numbers(tenant)
    assert (body["conversations"], body["runs"], body["stop_reasons"]) == (0, 0, [])


@pytest.mark.parametrize("days", ["0", "91", "x"])
def test_the_period_is_limited(tenant: Tenant, days: str) -> None:
    assert client_of(tenant).get(URL, {"days": days}).status_code == 400


def test_the_statistics_need_a_token(db: None) -> None:
    assert DocumentedClient().get(URL).status_code == 401


def test_the_query_count_is_fixed(tenant: Tenant, django_assert_max_num_queries: Callable[..., Any]) -> None:
    for _ in range(3):
        run(conversation(tenant, handed_off=True))
    client = client_of(tenant)
    with django_assert_max_num_queries(6):
        client.get(URL)
