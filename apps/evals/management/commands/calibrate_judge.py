from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError, CommandParser

from apps.evals.calibration import (
    CalibrationError,
    compare_with_ratings,
    load_items,
    load_ratings,
    render_report,
)
from apps.evals.judge import DEFAULT_JUDGE_PROMPT, JudgeConfig
from apps.evals.runner import EvalSetupError, resolve_judge

FOLDER = Path(settings.BASE_DIR) / "evals" / "calibration"


class Command(BaseCommand):
    help = (
        "Let the LLM judge score the calibration items and report how often it agrees with the "
        "manual ratings. Needs no database rows; makes one judge call per item."
    )

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--items", type=Path, default=FOLDER / "items.jsonl")
        parser.add_argument("--ratings", type=Path, default=FOLDER / "ratings.jsonl")
        parser.add_argument(
            "--judge-provider",
            default=settings.EVAL_JUDGE_PROVIDER,
            help="Judge provider (anthropic, claude_cli, fake); default: EVAL_JUDGE_PROVIDER",
        )
        parser.add_argument(
            "--judge-model", default=settings.EVAL_JUDGE_MODEL, help="Judge model; default: EVAL_JUDGE_MODEL"
        )
        parser.add_argument(
            "--judge-prompt", default=DEFAULT_JUDGE_PROMPT, help="Judge prompt version (default: %(default)s)"
        )
        parser.add_argument("--output", type=Path, help="Write the report to this file instead of stdout")

    def handle(
        self,
        *args: object,
        items: Path,
        ratings: Path,
        judge_provider: str,
        judge_model: str,
        judge_prompt: str,
        output: Path | None,
        **options: object,
    ) -> None:
        if not judge_provider:
            raise CommandError("no judge: pass --judge-provider or set EVAL_JUDGE_PROVIDER")
        config = JudgeConfig(provider=judge_provider, model=judge_model, prompt_version=judge_prompt)
        try:
            setup = resolve_judge(config)
            comparisons = compare_with_ratings(
                load_items(items), load_ratings(ratings), setup.provider, setup.config
            )
        except (CalibrationError, EvalSetupError, OSError) as error:
            raise CommandError(str(error)) from error
        report = render_report(comparisons, setup.config)
        if output is None:
            self.stdout.write(report, ending="")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(report, encoding="utf-8")
            self.stdout.write(f"Report written to {output}")
        if failed := sum(c.verdict is None for c in comparisons):
            raise CommandError(f"the judge failed on {failed} item(s), see the report")
