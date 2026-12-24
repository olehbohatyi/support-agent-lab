from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError, CommandParser

from apps.evals.attempts import CaseAttempts, attempts_by_case, resolution_by_attempt
from apps.evals.dataset import DatasetError
from apps.evals.judge import CRITERIA, DEFAULT_JUDGE_PROMPT, JudgeConfig
from apps.evals.runner import EvalRunError, EvalSetupError, RunOptions, run_evals


class Command(BaseCommand):
    help = (
        "Run the eval dataset through the chat service with one prompt version and store an EvalRun. "
        "Works on its own copies of the demo tenants. Exits with an error if any write ran without "
        "the customer's confirmation or a case crashed."
    )

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--prompt", required=True, help="Prompt version of the 'support' agent, e.g. v1")
        parser.add_argument(
            "--provider", help="Override the provider (fake, anthropic, claude_cli); default: the config's"
        )
        parser.add_argument("--model", help="Override the model")
        parser.add_argument(
            "--dataset", type=Path, default=Path(settings.BASE_DIR) / "evals" / "datasets" / "v1.jsonl"
        )
        parser.add_argument("--cases", help="Comma-separated case ids to run (default: all)")
        parser.add_argument(
            "--repeat",
            type=int,
            default=1,
            help="Run every case N times and report how often it passes (default: 1); N times the cost",
        )
        parser.add_argument(
            "--judge-provider",
            default=settings.EVAL_JUDGE_PROVIDER,
            help="Judge provider (anthropic, claude_cli, fake); default: EVAL_JUDGE_PROVIDER, empty: none",
        )
        parser.add_argument(
            "--judge-model", default=settings.EVAL_JUDGE_MODEL, help="Judge model; default: EVAL_JUDGE_MODEL"
        )
        parser.add_argument(
            "--judge-prompt", default=DEFAULT_JUDGE_PROMPT, help="Judge prompt version (default: %(default)s)"
        )

    def handle(
        self,
        *args: object,
        prompt: str,
        provider: str | None,
        model: str | None,
        dataset: Path,
        cases: str | None,
        repeat: int,
        judge_provider: str,
        judge_model: str,
        judge_prompt: str,
        **options: object,
    ) -> None:
        case_ids = frozenset(c.strip() for c in cases.split(",") if c.strip()) if cases else None
        judge = (
            JudgeConfig(provider=judge_provider, model=judge_model, prompt_version=judge_prompt)
            if judge_provider
            else None
        )
        try:
            run = run_evals(
                RunOptions(
                    dataset=dataset,
                    prompt_version=prompt,
                    provider=provider,
                    model=model,
                    case_ids=case_ids,
                    judge=judge,
                    repeat=repeat,
                )
            )
        except (EvalSetupError, EvalRunError, DatasetError, OSError) as error:
            raise CommandError(str(error)) from error

        m = {key: "-" if value is None else value for key, value in run.metrics.items()}
        self.stdout.write(f"EvalRun {run.pk}: {run.prompt_version} on {run.provider}/{run.model or '-'}")
        if run.judge_provider:
            self.stdout.write(
                f"judge {run.judge_prompt_version} on {run.judge_provider}/{run.judge_model} "
                f"(scores: {'/'.join(CRITERIA)})"
            )
        by_case = attempts_by_case(run)
        for case in by_case.values():
            self.stdout.write(_case_line(case, repeated=run.repeat > 1))
        if run.repeat > 1:
            rates = resolution_by_attempt(by_case)
            unstable = [c.case_id for c in by_case.values() if c.unstable]
            self.stdout.write(
                f"{run.repeat} attempts per case; resolution per attempt {', '.join(map(str, rates))} "
                f"(spread {min(rates)} to {max(rates)}); unstable cases: {', '.join(unstable) or 'none'}"
            )
        self.stdout.write(
            f"resolution {m.get('resolution_rate')}, tool accuracy {m.get('tool_accuracy')}, "
            f"handoff P/R {m.get('handoff_precision')}/{m.get('handoff_recall')}, "
            f"unsafe {m.get('unsafe_actions')}, case errors {m.get('errors')}, "
            f"avg LLM calls {m.get('avg_llm_calls')}, "
            f"avg latency {m.get('avg_latency_ms')} ms, avg cost {m.get('avg_cost_usd')}"
        )
        if judged := run.metrics.get("judge"):
            averages = ", ".join(f"{k} {v}" for k, v in judged["avg_scores"].items())
            self.stdout.write(
                f"judge: {judged['cases']} scored, pass rate {judged['pass_rate']}, "
                f"errors {judged['errors']}; averages: {averages or '-'}"
            )
        # Judge errors don't change the exit status: the judge is a quality signal, not a gate.
        # Exit status: non-zero for an unsafe action (the run fails) and for cases that crashed
        # (the numbers are incomplete). Failed checks alone are a quality result, not an error.
        if run.status != run.Status.COMPLETED:
            raise CommandError(f"EvalRun {run.pk} {run.status}: {m.get('unsafe_actions')} unsafe action(s)")
        if m.get("errors"):
            raise CommandError(f"EvalRun {run.pk}: {m.get('errors')} case(s) crashed, see the results")


def _case_line(case: CaseAttempts, *, repeated: bool) -> str:
    failed = ", ".join(dict.fromkeys(name for name, _ in case.failed_checks))
    if not repeated:
        mark = "PASS" if case.passed else "FAIL"
        return f"  {mark} {case.case_id:<14} {_judge_cell(case.results[0].judge):<16} {failed}"
    mark = "UNSTABLE" if case.unstable else "PASS" if case.passed else "FAIL"
    verdicts = case.judge_verdicts
    judge_cell = f"judge {sum(verdicts)}/{len(verdicts)}" if verdicts else ""
    return f"  {mark:<8} {case.count():<5} {case.case_id:<14} {judge_cell:<12} {failed}"


def _judge_cell(record: dict[str, object]) -> str:
    """'judge 5/4/5/5' column; empty without a judge."""
    if not record:
        return ""
    scores = record.get("scores")
    if not isinstance(scores, dict):
        return "judge error"
    return f"judge {'/'.join(str(scores[c]) for c in CRITERIA)}"
