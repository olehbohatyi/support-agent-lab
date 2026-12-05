from django.core.management.base import BaseCommand, CommandError, CommandParser

from apps.tenants.auth import issue_token
from apps.tenants.models import Tenant


class Command(BaseCommand):
    help = "Issue a new API token for a tenant (replaces the old one). The token is printed once."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("slug", help="Tenant slug, e.g. stadtwerke-musterstadt")

    def handle(self, *args: object, slug: str, **options: object) -> None:
        tenant = Tenant.objects.filter(slug=slug).first()
        if tenant is None:
            raise CommandError(f"No tenant with slug {slug!r}.")
        # Only the token goes to stdout, so `TOKEN=$(manage.py issue_token ...)` works.
        self.stdout.write(issue_token(tenant))
        self.stderr.write(f"Issued a new token for {tenant.slug}; the previous one no longer works.")
