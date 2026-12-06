from pathlib import Path

from django.core.management.base import BaseCommand, CommandError, CommandParser

from apps.evals.compare import compare_runs
from apps.evals.models import EvalRun


class Command(BaseCommand):
    help = (
        "Compare two eval runs as a markdown report: metrics before and after, per-category pass "
        "counts, and the cases that regressed or improved."
    )

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("run_a", type=int, help="EvalRun id of the baseline (before)")
        parser.add_argument("run_b", type=int, help="EvalRun id of the candidate (after)")
        parser.add_argument("--output", type=Path, help="Write the report to this file instead of stdout")

    def handle(self, *args: object, run_a: int, run_b: int, output: Path | None, **options: object) -> None:
        runs = EvalRun.objects.in_bulk([run_a, run_b])
        missing = [str(pk) for pk in (run_a, run_b) if pk not in runs]
        if missing:
            raise CommandError(f"no EvalRun with id {', '.join(missing)}")
        report = compare_runs(runs[run_a], runs[run_b])
        if output is None:
            self.stdout.write(report, ending="")
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
        self.stdout.write(f"Report written to {output}")
