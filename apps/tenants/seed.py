"""Synthetic demo data: two fictional utility providers with a few customers each.

Idempotent: running it twice updates the same rows instead of duplicating them.
It also resets them: edits made in the admin (e.g. a prompt) are overwritten.
All names, addresses and contacts are placeholders (Musterstadt, example.com).
The demo FAQ in kb/<tenant-slug>/ is loaded too.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from apps.crm_mock.models import Contract, Customer, Invoice
from apps.knowledge.loader import load_kb
from apps.tenants.models import AgentConfig, Tenant

DEFAULT_TOOLS = [
    "get_contract_info",
    "submit_meter_reading",
    "get_invoice_status",
    "change_billing_address",
    "handoff_to_human",
]

# Prompt v1 is deliberately naive: the baseline that evals compare other versions with.
PROMPT_V1 = (
    "You are the customer support assistant of {tenant}. "
    "Answer the customer's questions about their contract, meter readings and invoices. "
    "Reply in the customer's language."
)

# Prompt v2: explicit rules, tool-call examples and hand-off criteria. The active one (ADR-021).
# The code-level safety rules (apps.agent.context.SAFETY_RULES) are appended to both versions.
PROMPT_V2 = """\
You are the customer support assistant of {tenant}, an energy supplier. You help the customer
identified by the chat channel with their contracts, meter readings, invoices and billing address.

How to answer:
- Reply in the customer's language (German or English), short and friendly, at most a few sentences.
- State facts (amounts, dates, statuses, tariffs) only from tool results or the knowledge-base
  articles you are given. If you don't have the fact, say so and offer to hand off; never guess.
- Answer general questions (moving, cancellation, payment methods, outages) from the articles.
- If the request is unclear, ask one short question instead of guessing.
- Politely decline questions that have nothing to do with the customer's energy contract.

Using tools:
- Look things up before answering: "Is my invoice paid?" -> get_invoice_status, then answer with
  the status and amount it returns. "Which tariff do I have?" -> get_contract_info.
- Meter reading: you need the value in kWh and the reading date. "My meter shows 4711 today" ->
  submit_meter_reading with value_kwh 4711 and today's date. Ask for a missing value or date.
- Billing address: you need street with house number, postal code and city. Call
  change_billing_address as soon as you have all three. Ask for whatever is missing.
- After calling a change tool, the system asks the customer to confirm. Never say the change is
  done until a status note says it was made; never ask for the confirmation yourself.
- If the customer has several contracts and it is not clear which one is meant, ask.

When to hand off (call handoff_to_human with a short reason):
- the customer asks for a person, threatens legal action, or makes a formal complaint;
- the customer is abusive;
- the request needs something the tools can't do (tariff change, payment plan, refund, a dispute
  about an amount);
- a tool fails twice for the same request.
After handing off, tell the customer a colleague will take over; don't continue the case yourself.\
"""


PROMPTS = {"v1": PROMPT_V1, "v2": PROMPT_V2}
ACTIVE_PROMPT = "v2"


@dataclass(frozen=True)
class _CustomerSeed:
    number: str
    name: str
    language: str
    contract: str
    meter: str
    tariff: str
    address: str
    invoice: str
    amount: str
    status: str


_TENANTS: dict[str, tuple[str, list[_CustomerSeed]]] = {
    "stadtwerke-musterstadt": (
        "Stadtwerke Musterstadt (demo)",
        [
            _CustomerSeed(
                "SM-1001",
                "Erika Mustermann",
                "de",
                "SM-V-5001",
                "MZ-000101",
                "Strom Basis",
                "Musterstraße 1, 12345 Musterstadt",
                "SM-R-9001",
                "84.20",
                Invoice.Status.OPEN,
            ),
            _CustomerSeed(
                "SM-1002",
                "Max Mustermann",
                "de",
                "SM-V-5002",
                "MZ-000102",
                "Strom Öko",
                "Beispielweg 7, 12345 Musterstadt",
                "SM-R-9002",
                "112.75",
                Invoice.Status.OVERDUE,
            ),
            _CustomerSeed(
                "SM-1003",
                "Alex Example",
                "en",
                "SM-V-5003",
                "MZ-000103",
                "Gas Komfort",
                "Probeplatz 3, 12345 Musterstadt",
                "SM-R-9003",
                "63.10",
                Invoice.Status.PAID,
            ),
        ],
    ),
    "beispiel-energie": (
        "Beispiel Energie (demo)",
        [
            _CustomerSeed(
                "BE-2001",
                "Jana Beispiel",
                "de",
                "BE-V-6001",
                "MZ-000201",
                "Strom Flex",
                "Testallee 12, 54321 Beispielhausen",
                "BE-R-8001",
                "95.00",
                Invoice.Status.OPEN,
            ),
            _CustomerSeed(
                "BE-2002",
                "Sam Sample",
                "en",
                "BE-V-6002",
                "MZ-000202",
                "Strom Basis",
                "Demostraße 4, 54321 Beispielhausen",
                "BE-R-8002",
                "47.35",
                Invoice.Status.PAID,
            ),
        ],
    ),
}


def demo_customers() -> dict[str, list[tuple[str, str, str]]]:
    """Number, name and language of the demo customers, by tenant name (for the chat page)."""
    return {name: [(c.number, c.name, c.language) for c in people] for name, people in _TENANTS.values()}


def _invoice_dates(status: str, today: date) -> dict[str, date]:
    """Dates relative to today, so "overdue" really is past due and "open" is not."""
    if status == Invoice.Status.OPEN:
        return {"issued_on": today - timedelta(days=7), "due_on": today + timedelta(days=14)}
    return {"issued_on": today - timedelta(days=45), "due_on": today - timedelta(days=15)}


@dataclass(frozen=True)
class SeedResult:
    tenants: int
    customers: int


# The demo FAQ shipped with the repo: kb/<tenant-slug>/<name>.<lang>.md
KB_ROOT = Path(settings.BASE_DIR) / "kb"


DEMO_TENANTS = frozenset(_TENANTS)


@transaction.atomic
def seed_demo() -> SeedResult:
    customers = 0
    for slug in _TENANTS:
        tenant = seed_tenant(slug)
        customers += Customer.objects.for_tenant(tenant).count()
    return SeedResult(tenants=len(_TENANTS), customers=customers)


@transaction.atomic
def set_demo_provider(provider: str) -> None:
    """Point the active agent config of every demo tenant at one LLM provider."""
    for tenant in Tenant.objects.filter(slug__in=DEMO_TENANTS):
        # A model name belongs to its provider, so it goes back to the new provider's default.
        AgentConfig.objects.for_tenant(tenant).filter(name="support", is_active=True).update(
            provider=provider, model=""
        )


@transaction.atomic
def seed_tenant(demo_slug: str, *, copy_slug: str = "", copy_name: str = "") -> Tenant:
    """Create or reset one demo tenant, or a separate copy of it under another slug (evals)."""
    name = _TENANTS[demo_slug][0]
    tenant, _ = Tenant.objects.update_or_create(
        slug=copy_slug or demo_slug, defaults={"name": copy_name or name}
    )
    has_active = AgentConfig.objects.for_tenant(tenant).filter(name="support", is_active=True).exists()
    for version, prompt in PROMPTS.items():
        AgentConfig.objects.update_or_create(
            tenant=tenant,
            name="support",
            prompt_version=version,
            defaults={
                "system_prompt": prompt.format(tenant=name),
                "enabled_tools": DEFAULT_TOOLS,
            },
            # provider and is_active only on create: a re-seed must not undo what was switched
            # in the admin, and a second active config would break uniq_agentconfig_active.
            create_defaults={
                "system_prompt": prompt.format(tenant=name),
                "provider": AgentConfig.Provider.FAKE,
                "enabled_tools": DEFAULT_TOOLS,
                "is_active": version == ACTIVE_PROMPT and not has_active,
            },
        )
    seed_crm(tenant, demo_slug)
    kb_dir = KB_ROOT / demo_slug
    if kb_dir.is_dir():
        load_kb(tenant, kb_dir, prune=True)
    return tenant


@transaction.atomic
def seed_crm(tenant: Tenant, demo_slug: str) -> None:
    """Customers, contracts and invoices of a demo tenant, back to their original values."""
    today = timezone.localdate()
    for p in _TENANTS[demo_slug][1]:
        customer, _ = Customer.objects.update_or_create(
            tenant=tenant,
            customer_number=p.number,
            defaults={
                "full_name": p.name,
                "language": p.language,
                "email": f"{p.number.lower()}@example.com",
                "phone": "+49 000 " + p.number[-4:],
            },
        )
        contract, _ = Contract.objects.update_or_create(
            tenant=tenant,
            contract_number=p.contract,
            defaults={
                "customer": customer,
                "meter_number": p.meter,
                "tariff": p.tariff,
                "billing_address": p.address,
            },
        )
        Invoice.objects.update_or_create(
            tenant=tenant,
            invoice_number=p.invoice,
            defaults={
                "contract": contract,
                "amount": Decimal(p.amount),
                "status": p.status,
                **_invoice_dates(p.status, today),
            },
        )
