"""B-06: chat API, tenant tokens, trace endpoint."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from io import StringIO

import pytest
from django.core.management import call_command
from rest_framework.test import APIClient

from apps.agent import service
from apps.agent.llm.base import CompletionConfig
from apps.agent.llm.fake import FakeProvider, fake_text, fake_tool_call
from apps.agent.loop import AgentLoop, RunLimits
from apps.agent.models import AgentRun
from apps.agent.tools.crm_tools import default_registry
from apps.conversations.models import Conversation, Message
from apps.crm_mock.models import Customer
from apps.tenants.auth import hash_token, issue_token
from apps.tenants.models import AgentConfig, Tenant
from apps.tenants.seed import seed_demo

ALPHA = "stadtwerke-musterstadt"
BETA = "beispiel-energie"


@dataclass
class Api:
    alpha: APIClient
    beta: APIClient
    anonymous: APIClient
    alpha_tenant: Tenant
    beta_tenant: Tenant
    alpha_customer: str
    beta_customer: str


def _client(token: str | None = None) -> APIClient:
    client = APIClient()
    if token:
        client.credentials(HTTP_AUTHORIZATION=f"Bearer {token}")
    return client


@pytest.fixture
def api(db: None) -> Api:
    seed_demo()
    alpha = Tenant.objects.get(slug=ALPHA)
    beta = Tenant.objects.get(slug=BETA)
    alpha_customer = first_customer_number(alpha)
    beta_customer = first_customer_number(beta)
    return Api(
        alpha=_client(issue_token(alpha)),
        beta=_client(issue_token(beta)),
        anonymous=_client(),
        alpha_tenant=alpha,
        beta_tenant=beta,
        alpha_customer=alpha_customer,
        beta_customer=beta_customer,
    )


def first_customer_number(tenant: Tenant) -> str:
    return Customer.objects.for_tenant(tenant).order_by("customer_number").first().customer_number


def _start(client: APIClient, customer_number: str | None) -> int:
    response = client.post("/api/v1/conversations", {"customer_number": customer_number}, format="json")
    assert response.status_code == 201, response.content
    return response.json()["id"]


def _say(client: APIClient, conversation_id: int, text: str, **headers: str):  # type: ignore[no-untyped-def]
    return client.post(
        f"/api/v1/conversations/{conversation_id}/messages", {"content": text}, format="json", **headers
    )


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeProvider]:
    """Replace the configured provider with a scripted FakeProvider for the next requests."""

    def install(*steps: object, limits: RunLimits | None = None) -> FakeProvider:
        provider = FakeProvider.scripted(list(steps))  # type: ignore[arg-type]

        def make_loop(config: AgentConfig) -> AgentLoop:
            loop = AgentLoop.from_agent_config(config, provider=provider, registry=default_registry())
            if limits is not None:
                loop.limits = limits
            return loop

        monkeypatch.setattr(service, "make_loop", make_loop)
        return provider

    return install


# --- auth --------------------------------------------------------------------------------------


def test_no_token_is_401(api: Api) -> None:
    response = api.anonymous.post("/api/v1/conversations", {}, format="json")
    assert response.status_code == 401
    assert response["WWW-Authenticate"].startswith("Bearer")


@pytest.mark.parametrize("header", ["Bearer wrong", "Bearer", "Bearer a b", "Token abc"])
def test_bad_credentials_are_401(api: Api, header: str) -> None:
    client = APIClient()
    client.credentials(HTTP_AUTHORIZATION=header)
    assert client.get("/api/v1/conversations/1").status_code == 401


def test_only_the_token_hash_is_stored(api: Api) -> None:
    token = issue_token(api.alpha_tenant)
    api.alpha_tenant.refresh_from_db()
    assert api.alpha_tenant.api_token_hash == hash_token(token)
    assert token not in api.alpha_tenant.api_token_hash


def test_issue_token_command_rotates_the_token(api: Api) -> None:
    out = StringIO()
    call_command("issue_token", ALPHA, stdout=out, stderr=StringIO())
    new_token = out.getvalue().strip()

    assert new_token.startswith("sal_")
    assert api.alpha.post("/api/v1/conversations", {}, format="json").status_code == 401  # old token
    assert _client(new_token).post("/api/v1/conversations", {}, format="json").status_code == 201


# --- tenancy -----------------------------------------------------------------------------------


def test_another_tenants_conversation_is_404(api: Api) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)

    assert api.beta.get(f"/api/v1/conversations/{conversation_id}").status_code == 404
    assert _say(api.beta, conversation_id, "Hallo").status_code == 404
    assert not Message.objects.exists()
    assert not AgentRun.objects.exists()


def test_another_tenants_customer_cannot_be_bound(api: Api) -> None:
    response = api.alpha.post("/api/v1/conversations", {"customer_number": api.beta_customer}, format="json")
    assert response.status_code == 400
    assert response.json()["error"] == "unknown_customer"


# --- dialogue ----------------------------------------------------------------------------------


def test_a_dialogue_through_the_api(api: Api) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)

    first = _say(api.alpha, conversation_id, "Hallo")
    assert first.status_code == 201
    body = first.json()
    assert body["stop_reason"] == "final_answer"
    assert body["status"] == "open"
    assert body["reply"] == "(fake) You said: Hallo"  # the seeded config uses the echo fake

    _say(api.alpha, conversation_id, "Danke")
    detail = api.alpha.get(f"/api/v1/conversations/{conversation_id}").json()
    assert [m["role"] for m in detail["messages"]] == ["customer", "assistant", "customer", "assistant"]
    assert len(detail["runs"]) == 2
    assert detail["runs"][0]["steps"][0]["kind"] == "llm_call"
    assert detail["customer_number"] == api.alpha_customer


def test_the_history_reaches_the_model(api: Api, scripted: Callable[..., FakeProvider]) -> None:
    provider = scripted(fake_text("Erste Antwort"), fake_text("Zweite Antwort"))
    conversation_id = _start(api.alpha, api.alpha_customer)
    _say(api.alpha, conversation_id, "Frage eins")
    _say(api.alpha, conversation_id, "Frage zwei")

    seen = [m.content for m in provider.calls[1].messages]
    assert seen == ["Frage eins", "Erste Antwort", "Frage zwei"]


def test_tool_calls_show_up_in_the_trace(api: Api, scripted: Callable[..., FakeProvider]) -> None:
    scripted(fake_tool_call("get_contract_info", {"contract_number": None}), fake_text("Ihr Tarif ..."))
    conversation_id = _start(api.alpha, api.alpha_customer)
    _say(api.alpha, conversation_id, "Welcher Tarif?")

    steps = api.alpha.get(f"/api/v1/conversations/{conversation_id}").json()["runs"][0]["steps"]
    assert [s["kind"] for s in steps] == ["llm_call", "tool_call", "tool_result", "llm_call"]
    assert steps[2]["payload"]["ok"] is True


def test_a_run_that_gives_up_hands_off_with_a_fallback_reply(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    call = fake_tool_call("get_contract_info", {"contract_number": None})
    scripted(call, call, limits=RunLimits(max_steps=2, token_budget=100_000))
    conversation_id = _start(api.alpha, api.alpha_customer)
    body = _say(api.alpha, conversation_id, "Hallo").json()

    assert body["stop_reason"] == "max_steps"
    assert body["status"] == "handed_off"
    assert body["reply"] == service.NOT_FINISHED_REPLY
    conversation = Conversation.objects.get(pk=conversation_id)
    assert conversation.handoff_reason == "agent_limit"


def test_a_handed_off_conversation_refuses_new_messages(api: Api) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)
    Conversation.objects.filter(pk=conversation_id).update(status=Conversation.Status.HANDED_OFF)

    response = _say(api.alpha, conversation_id, "Hallo?")
    assert response.status_code == 409
    assert response.json()["error"] == "conversation_not_open"


def test_empty_message_is_400(api: Api) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)
    assert _say(api.alpha, conversation_id, "   ").status_code == 400


def test_no_active_agent_config_is_503(api: Api) -> None:
    AgentConfig.objects.filter(tenant=api.alpha_tenant).update(is_active=False)
    conversation_id = _start(api.alpha, api.alpha_customer)
    assert _say(api.alpha, conversation_id, "Hallo").status_code == 503


# --- request id --------------------------------------------------------------------------------


def test_a_retried_request_is_replayed_not_rerun(api: Api, scripted: Callable[..., FakeProvider]) -> None:
    provider = scripted(fake_text("Einmal"))
    conversation_id = _start(api.alpha, api.alpha_customer)

    first = _say(api.alpha, conversation_id, "Hallo", HTTP_X_REQUEST_ID="client-req-1")
    second = _say(api.alpha, conversation_id, "Hallo", HTTP_X_REQUEST_ID="client-req-1")

    assert (first.status_code, second.status_code) == (201, 200)
    assert second.json()["replayed"] is True
    assert second.json()["reply"] == first.json()["reply"] == "Einmal"
    assert len(provider.calls) == 1
    assert Message.objects.filter(role=Message.Role.CUSTOMER).count() == 1
    assert first["X-Request-ID"] == "client-req-1"


def test_an_invalid_request_id_is_replaced(api: Api) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)
    response = _say(api.alpha, conversation_id, "Hallo", HTTP_X_REQUEST_ID="bad id with spaces")

    assert response["X-Request-ID"] != "bad id with spaces"
    run = AgentRun.objects.get()
    assert run.request_id == response["X-Request-ID"]


def test_the_trace_endpoint_has_a_bounded_query_count(
    api: Api, django_assert_max_num_queries: Callable[..., object]
) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)
    for text in ["eins", "zwei", "drei"]:
        _say(api.alpha, conversation_id, text)
    with django_assert_max_num_queries(6):  # type: ignore[attr-defined]
        assert api.alpha.get(f"/api/v1/conversations/{conversation_id}").status_code == 200


def test_completion_config_is_unchanged_by_the_api(api: Api, scripted: Callable[..., FakeProvider]) -> None:
    provider = scripted(fake_text("ok"))
    conversation_id = _start(api.alpha, api.alpha_customer)
    _say(api.alpha, conversation_id, "Hallo")
    config: CompletionConfig = provider.calls[0].config
    assert "Stadtwerke Musterstadt" in config.system  # the tenant's own prompt
