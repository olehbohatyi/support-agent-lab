from django.core.management.base import BaseCommand, CommandParser

from apps.tenants.models import AgentConfig, Tenant
from apps.tenants.seed import seed_demo, set_demo_provider


class Command(BaseCommand):
    help = (
        "Create or reset the two synthetic demo tenants with customers, contracts and invoices. "
        "Re-running overwrites admin edits to the seeded rows (e.g. the v1 system prompt)."
    )

    def add_arguments(self, parser: CommandParser) -> None:
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            "--if-empty",
            action="store_true",
            help="Do nothing when there is any tenant: safe to run on every start.",
        )
        group.add_argument(
            "--provider",
            choices=[p.value for p in AgentConfig.Provider],
            help="Switch both demo tenants to this LLM provider, e.g. claude_cli for local checks with "
            "a real model. Default: keep the one that is set.",
        )

    def handle(self, *args: object, if_empty: bool, provider: str | None, **options: object) -> None:
        if if_empty and Tenant.objects.exists():
            self.stdout.write("There are tenants already, nothing seeded.")
            return
        result = seed_demo()
        self.stdout.write(
            self.style.SUCCESS(f"Seeded {result.tenants} tenants, {result.customers} customers.")
        )
        if provider:
            set_demo_provider(provider)
            self.stdout.write(self.style.SUCCESS(f"Both now use the provider {provider}."))
