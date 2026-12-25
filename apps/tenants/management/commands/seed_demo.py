from django.core.management.base import BaseCommand, CommandParser

from apps.tenants.models import Tenant
from apps.tenants.seed import seed_demo


class Command(BaseCommand):
    help = (
        "Create or reset the two synthetic demo tenants with customers, contracts and invoices. "
        "Re-running overwrites admin edits to the seeded rows (e.g. the v1 system prompt)."
    )

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument(
            "--if-empty",
            action="store_true",
            help="Do nothing when there is any tenant: safe to run on every start.",
        )

    def handle(self, *args: object, if_empty: bool, **options: object) -> None:
        if if_empty and Tenant.objects.exists():
            self.stdout.write("There are tenants already, nothing seeded.")
            return
        result = seed_demo()
        self.stdout.write(
            self.style.SUCCESS(f"Seeded {result.tenants} tenants, {result.customers} customers.")
        )
