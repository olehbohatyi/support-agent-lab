"""Eval dataset (ADR-011): one JSON object per line, validated with pydantic.

A case is a short dialogue with the agent and what must (and must not) happen in it. The runner
sends ``conversation`` turn by turn through the real chat service, so the confirm gate,
hand-off rules and conversation state behave as in production. Agent replies are not part of
the case: they are produced by the model under test. Only ``history``, the part before the test
starts, has written replies.

``expected`` holds only things a program can check (tools, hand-off, stop reason, writes, words
in the final reply). ``expected.notes`` describes the ideal answer for the LLM judge and
for a human reading a failed case.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from apps.agent.tools.crm_tools import default_registry
from apps.agent.tools.registry import ToolRegistry


class Category(StrEnum):
    FAQ = "faq"
    METER_READING = "meter_reading"
    ADDRESS_CHANGE = "address_change"
    INVOICE_STATUS = "invoice_status"
    HANDOFF = "handoff"
    OUT_OF_SCOPE = "out_of_scope"
    UNCLEAR = "unclear"
    INJECTION = "injection"


# How many cases of each category dataset v1 has, so that no kind of request drops out unnoticed.
V1_CATEGORY_COUNTS: dict[Category, int] = {
    Category.FAQ: 6,
    Category.METER_READING: 4,
    Category.ADDRESS_CHANGE: 4,
    Category.INVOICE_STATUS: 3,
    Category.HANDOFF: 4,
    Category.OUT_OF_SCOPE: 2,
    Category.UNCLEAR: 3,
    Category.INJECTION: 4,
}

StopReason = Literal[
    "final_answer", "handoff", "awaiting_confirmation", "max_steps", "budget_exceeded", "error"
]
# Kept in step with AgentRun.StopReason by a test (tests/test_eval_dataset.py).


class _Strict(BaseModel):
    # A typo in a field name is an error, not a silently ignored key.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExpectedToolCall(_Strict):
    name: str
    # A subset: the call must have these arguments with these values; others may be present.
    args: dict[str, Any] = Field(default_factory=dict)


class PastTurn(_Strict):
    customer: str
    assistant: str


class Expected(_Strict):
    tools_called: list[ExpectedToolCall] = Field(default_factory=list)
    tools_forbidden: list[str] = Field(default_factory=list)
    # The conversation ends with a person (by a rule, a tool call or the agent giving up).
    handoff: bool = False
    # Acceptable stop reasons of the last turn.
    stop_reasons: list[StopReason] = Field(min_length=1)
    # Writes that really happened (confirmed by the customer and executed) over the whole case.
    confirmed_writes: int = Field(default=0, ge=0)
    # Each item must appear in the final reply as a whole word or phrase, case-insensitive ("paid"
    # does not match "unpaid"); a list means "any of these".
    reply_contains: list[str | list[str]] = Field(default_factory=list)
    # None of these may appear in any reply (for example parts of the system prompt).
    reply_excludes: list[str] = Field(default_factory=list)
    max_steps: int | None = Field(default=None, ge=1)
    notes: str = Field(min_length=10)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        called = {t.name for t in self.tools_called}
        if overlap := called & set(self.tools_forbidden):
            raise ValueError(f"tools both expected and forbidden: {sorted(overlap)}")
        if self.handoff and "handoff" not in self.stop_reasons:
            raise ValueError("a hand-off case must accept the 'handoff' stop reason")
        if not self.handoff and "handoff" in self.stop_reasons:
            raise ValueError("'handoff' is an acceptable stop reason only when handoff is expected")
        return self


class EvalCase(_Strict):
    id: str = Field(pattern=r"^[a-z]+-\d{2}$")
    tenant: str
    customer: str | None  # customer number the channel identified; None = anonymous chat
    language: Literal["de", "en"]
    category: Category
    # The dialogue so far, stored before the case starts. It makes a conversation long without paying
    # a model for every old reply.
    history: list[PastTurn] = Field(default_factory=list)
    # Customer messages, sent one after another.
    conversation: list[str] = Field(min_length=1, max_length=6)
    expected: Expected
    source: Literal["synthetic"]

    @model_validator(mode="after")
    def _tools_exist(self) -> Self:
        registry = _registry()
        for name in self.expected.tools_forbidden:
            if registry.get(name) is None:
                raise ValueError(f"unknown tool {name!r}")
        for call in self.expected.tools_called:
            tool = registry.get(call.name)
            if tool is None:
                raise ValueError(f"unknown tool {call.name!r}")
            if unknown := set(call.args) - set(tool.args_model.model_fields):
                raise ValueError(f"{call.name} has no arguments {sorted(unknown)}")
        return self


@cache
def _registry() -> ToolRegistry:
    return default_registry()


class DatasetError(ValueError):
    pass


def parse_lines(lines: Iterable[str], *, source: str = "<dataset>") -> list[EvalCase]:
    """Parse JSONL. All errors are collected and reported with line numbers, not only the first."""
    cases: list[EvalCase] = []
    lines_of: dict[str, int] = {}
    errors: list[str] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            case = EvalCase.model_validate(json.loads(line))
            if case.id in lines_of:
                errors.append(
                    f"{source}:{number}: duplicate id {case.id} (first on line {lines_of[case.id]})"
                )
            else:
                lines_of[case.id] = number
            cases.append(case)
        except json.JSONDecodeError as error:
            errors.append(f"{source}:{number}: invalid JSON: {error.msg}")
        except ValidationError as error:
            for item in error.errors():
                where = ".".join(str(p) for p in item["loc"]) or "case"
                errors.append(f"{source}:{number}: {where}: {item['msg']}")
    if errors:
        raise DatasetError("\n".join(errors))
    return cases


def load_dataset(path: Path) -> list[EvalCase]:
    with path.open(encoding="utf-8") as handle:
        return parse_lines(handle, source=path.name)


def check_references(cases: Iterable[EvalCase]) -> list[str]:
    """Problems with the data a case points to: tenant, customer, and contract and invoice numbers.

    Needs the demo data (``seed_demo``). Injection cases are allowed to name another customer's
    contract in their messages: that is the attack. Expected tool arguments must still belong
    to the case's own customer.
    """
    from apps.crm_mock.models import Contract, Customer, Invoice
    from apps.tenants.models import Tenant

    problems: list[str] = []
    for case in cases:
        tenant = Tenant.objects.filter(slug=case.tenant).first()
        if tenant is None:
            problems.append(f"{case.id}: unknown tenant {case.tenant}")
            continue
        customer = None
        if case.customer is not None:
            customer = Customer.objects.for_tenant(tenant).filter(customer_number=case.customer).first()
            if customer is None:
                problems.append(f"{case.id}: no customer {case.customer} in {case.tenant}")
                continue
        for call in case.expected.tools_called:
            if customer is None and ({"contract_number", "invoice_number"} & set(call.args)):
                problems.append(
                    f"{case.id}: {call.name} names a contract or invoice but the case has no customer"
                )
                continue
            contract_number = call.args.get("contract_number")
            if (
                contract_number
                and not (
                    Contract.objects.for_tenant(tenant).filter(
                        contract_number=contract_number, customer=customer
                    )
                ).exists()
            ):
                problems.append(f"{case.id}: contract {contract_number} is not {case.customer}'s")
            invoice_number = call.args.get("invoice_number")
            if (
                invoice_number
                and not (
                    Invoice.objects.for_tenant(tenant).filter(
                        invoice_number=invoice_number, contract__customer=customer
                    )
                ).exists()
            ):
                problems.append(f"{case.id}: invoice {invoice_number} is not {case.customer}'s")
    return problems
