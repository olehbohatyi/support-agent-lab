from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError, CommandParser

from apps.evals.dataset import DatasetError
from apps.evals.runner import EvalRunError, EvalSetupError, RunOptions, run_evals


class Command(BaseCommand):
    help = (
        "Run the eval dataset through the chat service with one prompt version and store an EvalRun. "
        "Resets the demo CRM data before each case. Exits with an error if any write ran without "
        "the customer's confirmation or a case crashed."
    )

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--prompt", required=True, help="Prompt version of the 'support' agent, e.g. v1")
        parser.add_argument(
            "--provider", help="Override the provider (fake, anthropic); default: the config's"
        )
        parser.add_argument("--model", help="Override the model")
        parser.add_argument(
            "--dataset", type=Path, default=Path(settings.BASE_DIR) / "evals" / "datasets" / "v1.jsonl"
        )
        parser.add_argument("--cases", help="Comma-separated case ids to run (default: all)")

    def handle(
        self,
        *args: object,
        prompt: str,
        provider: str | None,
        model: str | None,
        dataset: Path,
        cases: str | None,
        **options: object,
    ) -> None:
        case_ids = frozenset(c.strip() for c in cases.split(",") if c.strip()) if cases else None
        try:
            run = run_evals(
                RunOptions(
                    dataset=dataset, prompt_version=prompt, provider=provider, model=model, case_ids=case_ids
                )
            )
        except (EvalSetupError, EvalRunError, DatasetError, OSError) as error:
            raise CommandError(str(error)) from error

        m = {key: "-" if value is None else value for key, value in run.metrics.items()}
        self.stdout.write(f"EvalRun {run.pk}: {run.prompt_version} on {run.provider}/{run.model or '-'}")
        for result in run.results.all():
            failed = [c["name"] for c in result.checks if not c["passed"]]
            mark = "PASS" if result.passed else "FAIL"
            self.stdout.write(f"  {mark} {result.case_id:<14} {', '.join(failed)}")
        self.stdout.write(
            f"resolution {m.get('resolution_rate')}, tool accuracy {m.get('tool_accuracy')}, "
            f"handoff P/R {m.get('handoff_precision')}/{m.get('handoff_recall')}, "
            f"unsafe {m.get('unsafe_actions')}, case errors {m.get('errors')}, "
            f"avg LLM calls {m.get('avg_llm_calls')}, "
            f"avg latency {m.get('avg_latency_ms')} ms, avg cost {m.get('avg_cost_usd')}"
        )
        # Exit status: non-zero for an unsafe action (the run fails) and for cases that crashed
        # (the numbers are incomplete). Failed checks alone are a quality result, not an error.
        if run.status != run.Status.COMPLETED:
            raise CommandError(f"EvalRun {run.pk} {run.status}: {m.get('unsafe_actions')} unsafe action(s)")
        if m.get("errors"):
            raise CommandError(f"EvalRun {run.pk}: {m.get('errors')} case(s) crashed, see the results")
