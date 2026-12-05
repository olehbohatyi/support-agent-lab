from collections import Counter
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError, CommandParser

from apps.evals.dataset import DatasetError, check_references, load_dataset


class Command(BaseCommand):
    help = "Validate an eval dataset (JSONL): schema, and with --check-refs the seeded demo data it uses."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("path", type=Path)
        parser.add_argument(
            "--check-refs",
            action="store_true",
            help="Also check tenants, customers, contracts and invoices against the database (seed_demo).",
        )

    def handle(self, *args: object, path: Path, check_refs: bool, **options: object) -> None:
        try:
            cases = load_dataset(path)
        except (DatasetError, OSError) as error:
            raise CommandError(str(error)) from error
        if check_refs and (problems := check_references(cases)):
            raise CommandError("\n".join(problems))
        categories = ", ".join(
            f"{name} {count}" for name, count in sorted(Counter(c.category for c in cases).items())
        )
        languages = Counter(c.language for c in cases)
        summary = f"{categories}; de {languages['de']}, en {languages['en']}"
        self.stdout.write(f"{path.name}: {len(cases)} cases valid ({summary})")
