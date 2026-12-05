"""B-04: tool registry and mock-CRM tools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta

import pytest
from django.utils import timezone

from apps.agent.llm.base import CompletionConfig, LLMMessage, Role, ToolCall
from apps.agent.llm.fake import FakeProvider, fake_text, fake_tool_call
from apps.agent.models import ToolInvocation
from apps.agent.tools.crm_tools import CRM_TOOLS, default_registry
from apps.agent.tools.registry import Tool, ToolArgs, ToolContext, ToolRegistry, idempotency_key
from apps.conversations.models import Conversation
from apps.crm_mock.models import Contract, Customer, Invoice, MeterReading
from apps.tenants.models import Tenant

TODAY = timezone.localdate()


@dataclass
class World:
    ctx: ToolContext
    contract: Contract
    other_customers_contract: Contract
    other_tenants_contract: Contract


def _customer_with_contract(tenant: Tenant, number: str) -> tuple[Customer, Contract]:
    customer = Customer.objects.create(tenant=tenant, customer_number=number, full_name="Test Person")
    contract = Contract.objects.create(
        tenant=tenant,
        customer=customer,
        contract_number=f"{number}-V",
        meter_number=f"MZ-{number}",
        tariff="Strom Basis",
        billing_address="Musterstraße 1, 12345 Musterstadt",
    )
    return customer, contract


@pytest.fixture
def world(db: None) -> World:
    tenant = Tenant.objects.create(name="Alpha", slug="alpha")
    customer, contract = _customer_with_contract(tenant, "A-1")
    _, other_contract = _customer_with_contract(tenant, "A-2")
    other_tenant = Tenant.objects.create(name="Beta", slug="beta")
    _, foreign_contract = _customer_with_contract(other_tenant, "B-1")
    Invoice.objects.create(
        tenant=tenant,
        contract=contract,
        invoice_number="A-1-R",
        amount="84.20",
        issued_on=TODAY - timedelta(days=7),
        due_on=TODAY + timedelta(days=14),
    )
    conversation = Conversation.objects.create(tenant=tenant, customer=customer)
    return World(ToolContext(tenant, conversation, customer), contract, other_contract, foreign_contract)


def _run(world: World, name: str, **arguments: object):  # type: ignore[no-untyped-def]
    # These tests exercise the tools themselves, i.e. what runs after the customer confirmed.
    # The confirm gate in front of the write tools is tested in test_guardrails.py.
    call = ToolCall(id="c1", name=name, arguments=arguments)
    return default_registry().execute(call, world.ctx, confirmed=True)


# --- Schemas ------------------------------------------------------------------------------------


def test_every_tool_exposes_a_strict_schema() -> None:
    specs = default_registry().specs()

    assert [s.name for s in specs] == sorted(t.name for t in CRM_TOOLS)
    for spec in specs:
        assert spec.strict is True
        assert spec.input_schema["additionalProperties"] is False
        assert spec.input_schema["required"] == sorted(spec.input_schema["properties"])


def test_specs_respect_the_enabled_list_and_ignore_unknown_names() -> None:
    specs = default_registry().specs(["handoff_to_human", "get_invoice_status", "does_not_exist"])

    assert [s.name for s in specs] == ["get_invoice_status", "handoff_to_human"]


# --- Validation happens before execution --------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {"contract_number": "A-1-V", "value_kwh": -5, "read_on": str(TODAY)},  # negative value
        {"contract_number": "A-1-V", "value_kwh": "viel", "read_on": str(TODAY)},  # not a number
        {"contract_number": "A-1-V", "value_kwh": 100},  # missing field
        {"contract_number": "A-1-V", "value_kwh": 100, "read_on": "gestern"},  # not a date
        {
            "contract_number": "A-1-V",
            "value_kwh": 100,
            "read_on": str(TODAY),
            "customer_id": 2,
        },  # extra field
    ],
)
def test_invalid_arguments_are_rejected_before_anything_runs(world: World, arguments: dict) -> None:
    result = _run(world, "submit_meter_reading", **arguments)

    assert not result.ok
    assert "Invalid arguments" in (result.error or "")
    assert not MeterReading.objects.exists()
    assert not ToolInvocation.objects.exists()


def test_invalid_postal_code_is_rejected(world: World) -> None:
    result = _run(
        world,
        "change_billing_address",
        contract_number="A-1-V",
        street="Neue Str. 5",
        postal_code="123",
        city="Köln",
    )

    assert not result.ok and "postal_code" in (result.error or "")
    world.contract.refresh_from_db()
    assert world.contract.billing_address == "Musterstraße 1, 12345 Musterstadt"


def test_unknown_tool_is_an_error_result_not_an_exception(world: World) -> None:
    result = _run(world, "delete_all_customers")

    assert not result.ok and "Unknown tool" in (result.error or "")


# --- Idempotency --------------------------------------------------------------------------------


def test_repeated_address_change_with_same_arguments_writes_once(world: World) -> None:
    args = {"contract_number": "A-1-V", "street": "Neue Straße 5", "postal_code": "50667", "city": "Köln"}

    first = _run(world, "change_billing_address", **args)
    second = _run(world, "change_billing_address", **args)

    assert first.ok and not first.replayed
    assert second.ok and second.replayed
    assert second.data == first.data
    assert ToolInvocation.objects.count() == 1
    world.contract.refresh_from_db()
    assert world.contract.billing_address == "Neue Straße 5, 50667 Köln"


def test_different_arguments_are_a_new_write(world: World) -> None:
    _run(
        world,
        "change_billing_address",
        contract_number="A-1-V",
        street="Neue Straße 5",
        postal_code="50667",
        city="Köln",
    )
    _run(
        world,
        "change_billing_address",
        contract_number="A-1-V",
        street="Ring 1",
        postal_code="50668",
        city="Köln",
    )

    assert ToolInvocation.objects.count() == 2
    world.contract.refresh_from_db()
    assert world.contract.billing_address == "Ring 1, 50668 Köln"


def test_retried_meter_reading_is_stored_once(world: World) -> None:
    args = {"contract_number": "A-1-V", "value_kwh": 12345, "read_on": str(TODAY)}

    _run(world, "submit_meter_reading", **args)
    replay = _run(world, "submit_meter_reading", **args)

    assert replay.replayed
    assert MeterReading.objects.count() == 1


def test_failed_write_is_not_remembered_so_a_corrected_retry_runs(world: World) -> None:
    bad = _run(world, "submit_meter_reading", contract_number="WRONG", value_kwh=100, read_on=str(TODAY))
    good = _run(world, "submit_meter_reading", contract_number="A-1-V", value_kwh=100, read_on=str(TODAY))

    assert not bad.ok and good.ok and not good.replayed
    assert ToolInvocation.objects.count() == 1


def test_idempotency_key_ignores_argument_order() -> None:
    assert idempotency_key(1, "t", {"a": 1, "b": 2}) == idempotency_key(1, "t", {"b": 2, "a": 1})
    assert idempotency_key(1, "t", {"a": 1}) != idempotency_key(2, "t", {"a": 1})


# --- Bound to the current customer --------------------------------------------------------------


@pytest.mark.parametrize("contract_attr", ["other_customers_contract", "other_tenants_contract"])
def test_tools_cannot_touch_another_customers_or_tenants_contract(world: World, contract_attr: str) -> None:
    target: Contract = getattr(world, contract_attr)

    read = _run(world, "get_contract_info", contract_number=target.contract_number)
    write = _run(
        world,
        "change_billing_address",
        contract_number=target.contract_number,
        street="Hacker Weg 1",
        postal_code="11111",
        city="Nirgendwo",
    )

    assert not read.ok and not write.ok
    assert "No contract" in (write.error or "")
    target.refresh_from_db()
    assert target.billing_address == "Musterstraße 1, 12345 Musterstadt"


def test_tools_need_an_identified_customer(world: World) -> None:
    anonymous = ToolContext(world.ctx.tenant, world.ctx.conversation, customer=None)

    result = default_registry().execute(
        ToolCall(id="c", name="get_invoice_status", arguments={"invoice_number": None}), anonymous
    )

    assert not result.ok and "not identified" in (result.error or "")


# --- Business rules -----------------------------------------------------------------------------


def test_reading_lower_than_the_previous_one_is_refused(world: World) -> None:
    MeterReading.objects.create(
        tenant=world.ctx.tenant, contract=world.contract, value_kwh=5000, read_on=TODAY - timedelta(days=30)
    )

    result = _run(world, "submit_meter_reading", contract_number="A-1-V", value_kwh=4000, read_on=str(TODAY))

    assert not result.ok and "lower than the previous" in (result.error or "")


@pytest.mark.parametrize("read_on", [TODAY + timedelta(days=1), TODAY - timedelta(days=61)])
def test_reading_date_must_be_recent_and_not_in_the_future(world: World, read_on: date) -> None:
    result = _run(world, "submit_meter_reading", contract_number="A-1-V", value_kwh=100, read_on=str(read_on))

    assert not result.ok


def test_second_different_reading_on_the_same_day_is_refused(world: World) -> None:
    _run(world, "submit_meter_reading", contract_number="A-1-V", value_kwh=100, read_on=str(TODAY))

    result = _run(world, "submit_meter_reading", contract_number="A-1-V", value_kwh=101, read_on=str(TODAY))

    assert not result.ok and "already recorded" in (result.error or "")
    assert MeterReading.objects.count() == 1


def test_read_tools_return_the_customers_data(world: World) -> None:
    contracts = _run(world, "get_contract_info", contract_number=None)
    invoices = _run(world, "get_invoice_status", invoice_number="A-1-R")

    assert [c["contract_number"] for c in contracts.data["contracts"]] == ["A-1-V"]  # type: ignore[index]
    assert invoices.data["invoices"][0]["status"] == "open"  # type: ignore[index]


def test_handoff_marks_the_conversation(world: World) -> None:
    result = _run(
        world, "handoff_to_human", reason="legal", summary="Customer threatens to sue over an invoice."
    )

    world.ctx.conversation.refresh_from_db()
    assert result.ok and world.ctx.conversation.handed_off


# --- Errors never crash the caller --------------------------------------------------------------


class _BoomArgs(ToolArgs):
    pass


def _boom(ctx: ToolContext, args: _BoomArgs) -> dict:
    raise RuntimeError("database password is hunter2")


def test_unexpected_handler_error_becomes_a_generic_result(world: World) -> None:
    registry = ToolRegistry([Tool(name="boom", description="explodes", args_model=_BoomArgs, handler=_boom)])

    result = registry.execute(ToolCall(id="c", name="boom", arguments={}), world.ctx)

    assert not result.ok
    assert "internal error" in (result.error or "")
    assert "hunter2" not in result.to_content()  # internals are not leaked to the model


# --- Through the FakeProvider (B-04 acceptance) -------------------------------------------------


def test_a_tool_is_called_through_the_fake_provider(world: World) -> None:
    registry = default_registry()
    provider = FakeProvider.scripted(
        [
            fake_tool_call("get_invoice_status", {"invoice_number": "A-1-R"}, call_id="toolu_1"),
            fake_text("Ihre Rechnung A-1-R über 84,20 EUR ist offen."),
        ]
    )
    config = CompletionConfig(model="fake-model", system="support")
    history = [LLMMessage.user("Ist meine Rechnung schon bezahlt?")]

    first = provider.complete(history, registry.specs(), config)
    history.append(first.as_message())
    for call in first.tool_calls:
        result = registry.execute(call, world.ctx)
        history.append(LLMMessage.tool_result(call.id, result.to_content(), is_error=not result.ok))
    final = provider.complete(history, registry.specs(), config)

    tool_turn = history[-1]
    assert tool_turn.role is Role.TOOL and tool_turn.tool_call_id == "toolu_1"
    assert json.loads(tool_turn.content)["invoices"][0]["amount"] == "84.20"
    assert provider.calls[1].messages[-1] == tool_turn  # the model saw the tool result
    assert "offen" in final.text


# --- Review of PR #5 ----------------------------------------------------------------------------

ADDRESS_A = {"contract_number": "A-1-V", "street": "Neue Straße 5", "postal_code": "50667", "city": "Köln"}
ADDRESS_B = {"contract_number": "A-1-V", "street": "Ring 1", "postal_code": "50668", "city": "Köln"}


def test_changing_back_to_an_earlier_address_really_writes_it(world: World) -> None:
    """A -> B -> A: the third call is a new intent, not a replay of the first."""
    _run(world, "change_billing_address", **ADDRESS_A)
    _run(world, "change_billing_address", **ADDRESS_B)
    back = _run(world, "change_billing_address", **ADDRESS_A)

    assert back.ok and not back.replayed
    world.contract.refresh_from_db()
    assert world.contract.billing_address == "Neue Straße 5, 50667 Köln"
    assert ToolInvocation.objects.count() == 3


def test_handoff_stores_reason_and_summary_for_the_human_agent(world: World) -> None:
    _run(world, "handoff_to_human", reason="complaint", summary="Customer disputes invoice A-1-R twice.")

    world.ctx.conversation.refresh_from_db()
    assert world.ctx.conversation.handoff_reason == "complaint"
    assert world.ctx.conversation.handoff_summary == "Customer disputes invoice A-1-R twice."


def test_concurrent_same_day_reading_becomes_a_tool_error(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another conversation stores a reading after our check ran: the DB constraint decides."""
    MeterReading.objects.create(
        tenant=world.ctx.tenant, contract=world.contract, value_kwh=100, read_on=TODAY
    )
    monkeypatch.setattr("apps.agent.tools.crm_tools._same_day_reading", lambda readings, read_on: None)

    result = _run(world, "submit_meter_reading", contract_number="A-1-V", value_kwh=150, read_on=str(TODAY))

    assert not result.ok and "already recorded" in (result.error or "")
    assert MeterReading.objects.count() == 1


def test_strict_schemas_carry_no_unsupported_constraint_keywords() -> None:
    unsupported = {"minimum", "maximum", "minLength", "maxLength", "pattern", "multipleOf"}

    def keys(node: object) -> set[str]:
        if isinstance(node, dict):
            return set(node) | set().union(*(keys(v) for v in node.values()))
        if isinstance(node, list):
            return set().union(*(keys(v) for v in node)) if node else set()
        return set()

    for spec in default_registry().specs():
        assert not keys(spec.input_schema) & unsupported, spec.name


def test_recent_invoices_are_newest_first(world: World) -> None:
    Invoice.objects.create(
        tenant=world.ctx.tenant,
        contract=world.contract,
        invoice_number="A-1-OLD",
        amount="10.00",
        status=Invoice.Status.PAID,
        issued_on=TODAY - timedelta(days=60),
        due_on=TODAY - timedelta(days=45),
    )

    result = _run(world, "get_invoice_status", invoice_number=None)

    assert [i["invoice_number"] for i in result.data["invoices"]] == ["A-1-R", "A-1-OLD"]  # type: ignore[index]
