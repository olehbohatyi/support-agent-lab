"""The five mock-CRM tools of a utility provider's support agent (ADR-006)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Literal

from django.db import IntegrityError, transaction
from django.db.models import QuerySet
from django.utils import timezone
from pydantic import Field

from apps.agent.tools.registry import Tool, ToolArgs, ToolContext, ToolError, ToolRegistry
from apps.conversations.models import Conversation
from apps.crm_mock.models import Contract, Invoice, MeterReading

MAX_READING_AGE_DAYS = 60


# --- shared lookups ----------------------------------------------------------------------------


def _customer_contracts(ctx: ToolContext) -> QuerySet[Contract]:
    customer = ctx.require_customer()
    return Contract.objects.for_tenant(ctx.tenant).filter(customer=customer)


def _contract(ctx: ToolContext, contract_number: str) -> Contract:
    contract = _customer_contracts(ctx).filter(contract_number=contract_number).first()
    if contract is None:
        # Same message whether the contract exists for someone else or not at all.
        raise ToolError(f"No contract {contract_number} for this customer.")
    return contract


def _contract_data(contract: Contract) -> dict[str, Any]:
    return {
        "contract_number": contract.contract_number,
        "tariff": contract.tariff,
        "meter_number": contract.meter_number,
        "billing_address": contract.billing_address,
        "status": contract.status,
    }


# --- get_contract_info -------------------------------------------------------------------------


class GetContractInfoArgs(ToolArgs):
    contract_number: str | None = Field(
        description="Contract number, e.g. SM-V-5001. Null to list all contracts of the customer.",
        max_length=20,
    )


def get_contract_info(ctx: ToolContext, args: GetContractInfoArgs) -> dict[str, Any]:
    if args.contract_number:
        return {"contracts": [_contract_data(_contract(ctx, args.contract_number))]}
    return {"contracts": [_contract_data(c) for c in _customer_contracts(ctx)]}


# --- submit_meter_reading ----------------------------------------------------------------------


class SubmitMeterReadingArgs(ToolArgs):
    contract_number: str = Field(description="Contract the meter belongs to.", max_length=20)
    value_kwh: int = Field(description="Meter value in kWh, digits only.", ge=0, le=9_999_999)
    read_on: date = Field(description="Date the meter was read (YYYY-MM-DD).")


def submit_meter_reading(ctx: ToolContext, args: SubmitMeterReadingArgs) -> dict[str, Any]:
    contract = _contract(ctx, args.contract_number)
    today = timezone.localdate()
    if args.read_on > today:
        raise ToolError("The reading date is in the future.")
    if args.read_on < today - timedelta(days=MAX_READING_AGE_DAYS):
        raise ToolError(f"Readings older than {MAX_READING_AGE_DAYS} days cannot be submitted here.")

    readings = MeterReading.objects.for_tenant(ctx.tenant).filter(contract=contract)
    same_day = _same_day_reading(readings, args.read_on)
    if same_day is not None:
        raise ToolError(
            f"A reading of {same_day.value_kwh} kWh is already recorded for {args.read_on}. "
            "Hand off if it needs to be corrected."
        )
    previous = readings.filter(read_on__lt=args.read_on).order_by("-read_on").first()
    if previous is not None and args.value_kwh < previous.value_kwh:
        raise ToolError(
            f"The value is lower than the previous reading ({previous.value_kwh} kWh on {previous.read_on}). "
            "Ask the customer to check the number."
        )

    try:
        # Savepoint: a concurrent reading for the same day (another conversation) violates the
        # unique (tenant, contract, read_on) constraint; report it instead of failing the tool.
        with transaction.atomic():
            reading = MeterReading.objects.create(
                tenant=ctx.tenant, contract=contract, value_kwh=args.value_kwh, read_on=args.read_on
            )
    except IntegrityError as error:
        raise ToolError(f"A reading is already recorded for {args.read_on}.") from error
    return {
        "submitted": True,
        "contract_number": contract.contract_number,
        "value_kwh": reading.value_kwh,
        "read_on": reading.read_on.isoformat(),
    }


def _confirm_meter_reading(args: SubmitMeterReadingArgs, language: str) -> str:
    if language == "en":
        return (
            f"Shall I submit the meter reading {args.value_kwh} kWh from {args.read_on.isoformat()} "
            f"for contract {args.contract_number}? Please reply with yes or no."
        )
    return (
        f"Soll ich den Zählerstand {args.value_kwh} kWh vom {args.read_on.strftime('%d.%m.%Y')} "
        f"für Vertrag {args.contract_number} übermitteln? Bitte antworten Sie mit Ja oder Nein."
    )


def _same_day_reading(readings: QuerySet[MeterReading], read_on: date) -> MeterReading | None:
    return readings.filter(read_on=read_on).first()


# --- get_invoice_status ------------------------------------------------------------------------


class GetInvoiceStatusArgs(ToolArgs):
    invoice_number: str | None = Field(
        description="Invoice number, e.g. SM-R-9001. Null to list the customer's recent invoices.",
        max_length=20,
    )


def get_invoice_status(ctx: ToolContext, args: GetInvoiceStatusArgs) -> dict[str, Any]:
    customer = ctx.require_customer()
    invoices = (
        Invoice.objects.for_tenant(ctx.tenant)
        .filter(contract__customer=customer)
        .select_related("contract")
        .order_by("-issued_on", "-id")
    )
    if args.invoice_number:
        invoices = invoices.filter(invoice_number=args.invoice_number)
    found = list(invoices[:10])  # one query
    if args.invoice_number and not found:
        raise ToolError(f"No invoice {args.invoice_number} for this customer.")
    return {
        "invoices": [
            {
                "invoice_number": inv.invoice_number,
                "contract_number": inv.contract.contract_number,
                "amount": str(inv.amount),
                "currency": inv.currency,
                "status": inv.status,
                "issued_on": inv.issued_on.isoformat(),
                "due_on": inv.due_on.isoformat(),
            }
            for inv in found
        ]
    }


# --- change_billing_address (write, behind the confirm gate) ------------------------------------


class ChangeBillingAddressArgs(ToolArgs):
    contract_number: str = Field(description="Contract whose billing address changes.", max_length=20)
    street: str = Field(description="Street and house number.", min_length=3, max_length=120)
    postal_code: str = Field(description="German postal code, 5 digits.", pattern=r"^\d{5}$")
    city: str = Field(description="City.", min_length=2, max_length=80)


def change_billing_address(ctx: ToolContext, args: ChangeBillingAddressArgs) -> dict[str, Any]:
    contract = _contract(ctx, args.contract_number)
    new_address = f"{args.street.strip()}, {args.postal_code} {args.city.strip()}"
    old_address = contract.billing_address
    contract.billing_address = new_address
    contract.save(update_fields=["billing_address"])
    return {
        "changed": True,
        "contract_number": contract.contract_number,
        "old": old_address,
        "new": new_address,
    }


def _confirm_billing_address(args: ChangeBillingAddressArgs, language: str) -> str:
    address = f"{args.street.strip()}, {args.postal_code} {args.city.strip()}"
    if language == "en":
        return (
            f"Shall I change the billing address of contract {args.contract_number} to "
            f"“{address}”? Please reply with yes or no."
        )
    return (
        f"Soll ich die Rechnungsadresse für Vertrag {args.contract_number} auf „{address}“ ändern? "
        "Bitte antworten Sie mit Ja oder Nein."
    )


# --- handoff_to_human --------------------------------------------------------------------------


class HandoffArgs(ToolArgs):
    reason: Literal["legal", "complaint", "customer_request", "out_of_scope", "other"] = Field(
        description="Why a human should take over."
    )
    summary: str = Field(
        description="Two or three sentences for the human agent: the request and what was done.",
        min_length=10,
        max_length=600,
    )


def handoff_to_human(ctx: ToolContext, args: HandoffArgs) -> dict[str, Any]:
    conversation = ctx.conversation
    conversation.pending_action = None  # a person takes over; nothing waits for a yes any more
    conversation.status = Conversation.Status.HANDED_OFF
    # Stored on the conversation so the human agent sees why and what happened so far.
    conversation.handoff_reason = args.reason
    conversation.handoff_summary = args.summary
    conversation.save(
        update_fields=["pending_action", "status", "handoff_reason", "handoff_summary", "updated_at"]
    )
    return {"handed_off": True, "reason": args.reason}


# --- registry ----------------------------------------------------------------------------------

CRM_TOOLS = [
    Tool(
        name="get_contract_info",
        description="Look up the current customer's contracts: tariff, meter, billing address, status.",
        args_model=GetContractInfoArgs,
        handler=get_contract_info,
    ),
    Tool(
        name="submit_meter_reading",
        description=(
            "Record a meter reading for one of the current customer's contracts. "
            "Only call it with a value and date the customer gave you; the system asks the "
            "customer to confirm before anything is recorded."
        ),
        args_model=SubmitMeterReadingArgs,
        handler=submit_meter_reading,
        writes=True,
        requires_confirmation=True,
        confirm_question=_confirm_meter_reading,
    ),
    Tool(
        name="get_invoice_status",
        description="Look up the status, amount and due date of the current customer's invoices.",
        args_model=GetInvoiceStatusArgs,
        handler=get_invoice_status,
    ),
    Tool(
        name="change_billing_address",
        description=(
            "Change the billing address of one of the current customer's contracts. "
            "Call it as soon as the customer gives the new address: the system then asks the "
            "customer to confirm, and changes nothing until they do."
        ),
        args_model=ChangeBillingAddressArgs,
        handler=change_billing_address,
        writes=True,
        requires_confirmation=True,
        confirm_question=_confirm_billing_address,
    ),
    Tool(
        name="handoff_to_human",
        description=(
            "Hand the conversation to a human agent: legal questions, complaints, the customer asks "
            "for a person, or the request is outside what the tools can do."
        ),
        args_model=HandoffArgs,
        handler=handoff_to_human,
        writes=True,
    ),
]


def default_registry() -> ToolRegistry:
    return ToolRegistry(CRM_TOOLS)
