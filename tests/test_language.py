"""B-19: the fixed replies follow the language the customer writes in, not only the profile."""

from __future__ import annotations

from pathlib import Path

import pytest

from apps.agent import service
from apps.agent.guardrails import CHANGE_SAVED
from apps.agent.language import reply_language
from apps.agent.llm.errors import LLMPermanentError
from apps.agent.llm.fake import FakeProvider, fake_text, fake_tool_call
from apps.agent.loop import AgentLoop
from apps.agent.models import AgentRun
from apps.agent.tools.crm_tools import default_registry
from apps.conversations.models import Conversation
from apps.crm_mock.models import Customer
from apps.evals.dataset import load_dataset
from apps.tenants.models import AgentConfig
from apps.tenants.seed import seed_demo

V1 = Path("evals/datasets/v1.jsonl")
ADDRESS = {
    "contract_number": "SM-V-5001",
    "street": "Hafenstraße 1",
    "postal_code": "20457",
    "city": "Hamburg",
}


@pytest.mark.parametrize(
    ("messages", "profile", "expected"),
    [
        (["Please change my address to Hafenstraße 1, 20457 Hamburg"], "de", "en"),
        (["Wie alt darf ein Zählerstand sein?"], "en", "de"),
        (["Can you change my address?", "Auf der Heide 3, 20457 Hamburg"], "de", "en"),  # only an address
        (["Please change my address", "yes"], "de", "en"),
        (["Bitte ändern Sie meine Adresse", "ok"], "en", "de"),
        (["Hallo, ich habe eine Frage", "Sorry, can we do this in English? I need help"], "de", "en"),
        (["4711"], "en", "en"),  # nothing to go by: the profile
        (["4711"], "de", "de"),
        (["4711"], None, "de"),
        ([], "en", "en"),
    ],
)
def test_reply_language(messages: list[str], profile: str | None, expected: str) -> None:
    assert reply_language(messages, profile) == expected


def test_every_dataset_dialogue_is_recognised_even_with_the_wrong_profile() -> None:
    wrong = {"de": "en", "en": "de"}
    missed = [
        case.id
        for case in load_dataset(V1)
        for turns in range(1, len(case.conversation) + 1)
        if reply_language(case.conversation[:turns], wrong[case.language]) != case.language
    ]
    assert missed == []


def _say(
    monkeypatch: pytest.MonkeyPatch, conversation: Conversation, text: str, *steps: object
) -> service.ChatReply:
    provider = FakeProvider.scripted(list(steps))  # type: ignore[arg-type]

    def make_loop(config: AgentConfig) -> AgentLoop:
        return AgentLoop.from_agent_config(config, provider=provider, registry=default_registry())

    monkeypatch.setattr(service, "make_loop", make_loop)
    conversation.refresh_from_db()
    return service.post_customer_message(conversation.tenant, conversation, text, request_id=f"r-{text[:20]}")


@pytest.fixture
def german_profile(db: None) -> Conversation:
    seed_demo()
    customer = Customer.objects.get(customer_number="SM-1001")
    assert customer.language == "de"
    return Conversation.objects.create(tenant=customer.tenant, customer=customer)


def test_an_english_dialogue_gets_english_fixed_texts(
    german_profile: Conversation, monkeypatch: pytest.MonkeyPatch
) -> None:
    change = fake_tool_call("change_billing_address", ADDRESS)
    asked = _say(monkeypatch, german_profile, "Please change my billing address", change)
    assert asked.stop_reason == AgentRun.StopReason.AWAITING_CONFIRMATION
    assert asked.reply.startswith("Shall I change the billing address of contract SM-V-5001")

    done = _say(monkeypatch, german_profile, "yes", fake_text("Anything else?"))
    assert done.reply == f"{CHANGE_SAVED['en']}\n\nAnything else?"


@pytest.mark.parametrize(
    ("text", "language"),
    [("this is the third time I'm asking, you useless idiot bot", "en"), ("Ich rufe meinen Anwalt an", "de")],
)
def test_the_hand_off_rule_replies_in_the_customers_language(
    german_profile: Conversation, monkeypatch: pytest.MonkeyPatch, text: str, language: str
) -> None:
    reply = _say(monkeypatch, german_profile, text)  # no steps: no model call is allowed
    assert reply.reply == service.FALLBACK_REPLIES[language][AgentRun.StopReason.HANDOFF]  # type: ignore[index]


def test_a_failed_run_apologises_in_the_customers_language(
    german_profile: Conversation, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply = _say(monkeypatch, german_profile, "How much is my bill?", LLMPermanentError("provider down"))
    assert reply.reply == service.NOT_FINISHED_REPLY["en"]
