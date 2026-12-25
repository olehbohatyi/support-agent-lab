"""Chat API, tenant tokens, trace endpoint."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from io import StringIO

import pytest
from django.core.cache import cache
from django.core.management import call_command
from django.utils import timezone
from rest_framework.test import APIClient

from apps.agent import service
from apps.agent.llm.base import CompletionConfig
from apps.agent.llm.fake import FakeProvider, fake_text, fake_tool_call
from apps.agent.loop import AgentLoop, RunLimits
from apps.agent.models import AgentRun
from apps.agent.tools.crm_tools import default_registry
from apps.conversations.models import Conversation, Message
from apps.crm_mock.models import Customer
from apps.knowledge.models import KnowledgeDoc
from apps.tenants.auth import hash_token, issue_token
from apps.tenants.models import AgentConfig, Tenant
from apps.tenants.seed import seed_demo
from tests.openapi import DocumentedClient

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
    client = DocumentedClient()
    if token:
        client.credentials(HTTP_AUTHORIZATION=f"Bearer {token}")
    return client


@pytest.fixture
def api(db: None) -> Api:
    cache.clear()  # rate-limit counters live in the cache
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
    client = DocumentedClient()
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
    assert body["reply"] == service.NOT_FINISHED_REPLY["de"]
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


# --- review fixes (PR #7) ----------------------------------------------------------------------


def _claim(conversation_id: int, request_id: str, *, minutes_ago: int = 0) -> None:
    """Pretend another request holds the conversation (started ``minutes_ago``)."""
    Conversation.objects.filter(pk=conversation_id).update(
        active_request_id=request_id, active_since=timezone.now() - timedelta(minutes=minutes_ago)
    )


def test_the_same_request_id_in_flight_is_409_and_runs_nothing(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    provider = scripted(fake_text("nie"))
    conversation_id = _start(api.alpha, api.alpha_customer)
    _claim(conversation_id, "client-req-1")

    response = _say(api.alpha, conversation_id, "Hallo", HTTP_X_REQUEST_ID="client-req-1")

    assert response.status_code == 409
    assert response.json()["error"] == "request_in_progress"
    assert provider.calls == []
    assert not Message.objects.exists()


def test_one_message_per_conversation_at_a_time(api: Api, scripted: Callable[..., FakeProvider]) -> None:
    provider = scripted(fake_text("nie"))
    conversation_id = _start(api.alpha, api.alpha_customer)
    _claim(conversation_id, "someone-else")

    response = _say(api.alpha, conversation_id, "Hallo")

    assert response.status_code == 409
    assert response.json()["error"] == "conversation_busy"
    assert provider.calls == []


def test_a_stale_claim_is_taken_over_and_its_run_closed(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    scripted(fake_text("Jetzt aber"))
    conversation_id = _start(api.alpha, api.alpha_customer)
    dead = AgentRun.objects.create(
        tenant=api.alpha_tenant,
        conversation_id=conversation_id,
        request_id="client-req-1",
        provider="fake",
        model="fake-model",
        max_steps=8,
        token_budget=1000,
    )
    _claim(conversation_id, "client-req-1", minutes_ago=10)

    response = _say(api.alpha, conversation_id, "Hallo", HTTP_X_REQUEST_ID="client-req-1")

    assert response.status_code == 201
    assert response.json()["reply"] == "Jetzt aber"
    dead.refresh_from_db()
    assert dead.stop_reason == AgentRun.StopReason.ERROR
    assert "abandoned" in dead.error


def test_the_claim_is_released_after_a_request(api: Api) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)
    _say(api.alpha, conversation_id, "Hallo")
    conversation = Conversation.objects.get(pk=conversation_id)
    assert (conversation.active_request_id, conversation.active_since) == ("", None)


def test_a_crash_stores_no_messages_and_releases_the_claim(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    class Exploding:
        registry = None

        def run(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("process died")

    monkeypatch.setattr(service, "make_loop", lambda config: Exploding())
    conversation_id = _start(api.alpha, api.alpha_customer)
    with pytest.raises(RuntimeError):
        _say(api.alpha, conversation_id, "Hallo")

    assert not Message.objects.exists()  # neither the question nor half an answer
    assert Conversation.objects.get(pk=conversation_id).active_request_id == ""


def test_a_reused_request_id_with_other_content_is_409(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    scripted(fake_text("Erste"))
    conversation_id = _start(api.alpha, api.alpha_customer)
    _say(api.alpha, conversation_id, "Frage A", HTTP_X_REQUEST_ID="client-req-1")

    response = _say(api.alpha, conversation_id, "Frage B", HTTP_X_REQUEST_ID="client-req-1")

    assert response.status_code == 409
    assert response.json()["error"] == "request_id_reused"


def test_another_tenant_reusing_a_request_id_gets_its_own_run(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    scripted(fake_text("Alpha-Antwort"), fake_text("Beta-Antwort"))
    alpha_conversation = _start(api.alpha, api.alpha_customer)
    beta_conversation = _start(api.beta, api.beta_customer)
    _say(api.alpha, alpha_conversation, "Hallo", HTTP_X_REQUEST_ID="shared-id")

    response = _say(api.beta, beta_conversation, "Hallo", HTTP_X_REQUEST_ID="shared-id")

    assert response.status_code == 201
    assert response.json()["replayed"] is False
    assert response.json()["reply"] == "Beta-Antwort"


def test_messages_are_rate_limited_per_tenant(api: Api, settings: object) -> None:
    settings.AGENT_MESSAGE_RATE = "2/min"  # type: ignore[attr-defined]
    cache.clear()
    conversation_id = _start(api.alpha, api.alpha_customer)
    beta_conversation = _start(api.beta, api.beta_customer)

    codes = [_say(api.alpha, conversation_id, f"Nachricht {i}").status_code for i in range(3)]

    assert codes == [201, 201, 429]
    assert _say(api.beta, beta_conversation, "Hallo").status_code == 201  # other tenant unaffected


# --- context builder ---------------------------------------------------------------------------


def test_the_model_gets_kb_articles_and_the_run_records_them(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    provider = scripted(fake_text("Bis zum 20. des Monats."))
    conversation_id = _start(api.alpha, api.alpha_customer)
    _say(api.alpha, conversation_id, "Kann ich meinen Abschlag senken?")

    system = provider.calls[0].config.system
    assert '<kb_article title="Abschlag ändern"' in system
    run = AgentRun.objects.get()
    assert run.system_prompt == system
    assert run.context["kb_docs"][0]["source_path"] == "abschlag.de.md"


ABSCHLAG = {"title": "Abschlag ändern", "source_path": "abschlag.de.md"}


def test_the_reply_and_the_trace_name_the_kb_articles(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    scripted(fake_text("Bis zum 20. des Monats."))
    conversation_id = _start(api.alpha, api.alpha_customer)
    question = "Kann ich meinen Abschlag senken?"
    first = _say(api.alpha, conversation_id, question, HTTP_X_REQUEST_ID="kb-1").json()
    replay = _say(api.alpha, conversation_id, question, HTTP_X_REQUEST_ID="kb-1").json()

    assert first["kb_articles"][0] == ABSCHLAG
    assert replay["replayed"] is True
    assert replay["kb_articles"] == first["kb_articles"]
    trace = api.alpha.get(f"/api/v1/conversations/{conversation_id}").json()
    assert trace["runs"][0]["kb_articles"] == first["kb_articles"]


def test_the_articles_are_those_of_the_run_not_of_the_kb_now(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    scripted(fake_text("Bis zum 20. des Monats."))
    conversation_id = _start(api.alpha, api.alpha_customer)
    _say(api.alpha, conversation_id, "Kann ich meinen Abschlag senken?")
    KnowledgeDoc.objects.for_tenant(api.alpha_tenant).delete()

    trace = api.alpha.get(f"/api/v1/conversations/{conversation_id}").json()
    assert trace["runs"][0]["kb_articles"][0] == ABSCHLAG


def test_no_articles_when_the_model_was_not_asked(api: Api) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)
    reply = _say(api.alpha, conversation_id, "Abschlag! Ich will mit einem Menschen sprechen").json()

    assert reply["stop_reason"] == "handoff"
    assert reply["kb_articles"] == []


def test_a_run_stored_before_titles_were_recorded_still_loads(api: Api) -> None:
    conversation_id = _start(api.alpha, api.alpha_customer)
    _say(api.alpha, conversation_id, "Kann ich meinen Abschlag senken?")
    run = AgentRun.objects.get()
    run.context["kb_docs"] = [{"id": 1, "source_path": "abschlag.de.md", "rank": 0.5}]
    run.save(update_fields=["context"])

    trace = api.alpha.get(f"/api/v1/conversations/{conversation_id}").json()
    assert trace["runs"][0]["kb_articles"] == [{"title": None, "source_path": "abschlag.de.md"}]


def test_the_trace_says_what_happened_to_a_pending_change(
    api: Api, scripted: Callable[..., FakeProvider]
) -> None:
    """The confirmed write runs before the loop, so the steps alone would not show it."""
    conversation_id = _start(api.alpha, api.alpha_customer)
    today = timezone.localdate().isoformat()
    reading = {"value_kwh": 4711, "read_on": today, "contract_number": "SM-V-5001"}
    scripted(fake_tool_call("submit_meter_reading", reading))
    assert _say(api.alpha, conversation_id, "4711 kWh").json()["stop_reason"] == "awaiting_confirmation"
    scripted(fake_text("Gern."))
    _say(api.alpha, conversation_id, "Ja")

    asked, confirmed = api.alpha.get(f"/api/v1/conversations/{conversation_id}").json()["runs"]
    assert asked["confirmation"] is None
    assert "the change was made (submit_meter_reading)" in confirmed["confirmation"]
    assert [step["kind"] for step in confirmed["steps"]] == ["llm_call"]
