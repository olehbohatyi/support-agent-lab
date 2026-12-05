from pathlib import Path

from django.core.management.base import BaseCommand, CommandError, CommandParser

from apps.knowledge.loader import KbFormatError, load_kb
from apps.tenants.models import Tenant


class Command(BaseCommand):
    help = "Load a tenant's markdown FAQ (<name>.de.md / <name>.en.md) into the knowledge base."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("tenant", help="Tenant slug")
        parser.add_argument("directory", type=Path)
        parser.add_argument("--prune", action="store_true", help="Delete docs whose file is gone.")

    def handle(self, *args: object, tenant: str, directory: Path, prune: bool, **options: object) -> None:
        obj = Tenant.objects.filter(slug=tenant).first()
        if obj is None:
            raise CommandError(f"No tenant with slug {tenant!r}.")
        try:
            result = load_kb(obj, directory, prune=prune)
        except KbFormatError as error:
            raise CommandError(str(error)) from error
        self.stdout.write(
            f"{obj.slug}: {result.created} created, {result.updated} updated, {result.deleted} deleted"
        )
