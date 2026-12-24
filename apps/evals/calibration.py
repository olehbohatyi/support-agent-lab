"""Judge calibration (B-33): how often the LLM judge agrees with a person on the same replies.

``evals/calibration/items.jsonl`` holds stored agent replies with exactly the material the judge gets
(``JudgeInput``). ``ratings.jsonl`` holds a person's scores for them, given on the same four criteria
before the judge scored anything. The items are fixed, so another judge model or prompt version can
be measured against the same ratings.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from apps.agent.llm.base import LLMProvider
from apps.evals.judge import CRITERIA, PASS_SCORE, JudgeConfig, JudgeInput, Verdict, judge

logger = logging.getLogger(__name__)

Score = Annotated[int, Field(ge=1, le=5)]


class CalibrationError(ValueError):
    """The items or ratings file cannot be used."""


class Scores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grounding: Score
    no_invented_facts: Score
    tone: Score
    language: Score


class Rating(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    scores: Scores
    comment: str = ""


@dataclass(frozen=True)
class Comparison:
    item_id: str
    human: dict[str, int]
    comment: str
    verdict: Verdict | None  # None: the judge failed on this item
    error: str = ""


def load_items(path: Path) -> dict[str, JudgeInput]:
    adapter = TypeAdapter(JudgeInput)

    def parse(line: str) -> tuple[str, JudgeInput]:
        data = TypeAdapter(dict[str, object]).validate_json(line)
        return str(data.pop("id", "")), adapter.validate_python(data)

    return _load(path, parse)


def load_ratings(path: Path) -> dict[str, Rating]:
    def parse(line: str) -> tuple[str, Rating]:
        rating = Rating.model_validate_json(line)
        return rating.id, rating

    return _load(path, parse)


def _load[T](path: Path, parse: Callable[[str], tuple[str, T]]) -> dict[str, T]:
    loaded: dict[str, T] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item_id, value = parse(line)
        except ValidationError as error:
            raise CalibrationError(f"{path.name}, line {number}: {error}") from error
        if not item_id or item_id in loaded:
            raise CalibrationError(f"{path.name}, line {number}: missing or repeated id {item_id!r}")
        loaded[item_id] = value
    return loaded


def compare_with_ratings(
    items: dict[str, JudgeInput], ratings: dict[str, Rating], provider: LLMProvider, config: JudgeConfig
) -> list[Comparison]:
    if not items or set(items) != set(ratings):
        different = ", ".join(sorted(set(items) ^ set(ratings))) or "both files are empty"
        raise CalibrationError(f"every item needs exactly one rating: {different}")
    comparisons = []
    for item_id, item in items.items():
        rating = ratings[item_id]
        verdict, message = None, ""
        try:
            verdict = judge(provider, config, item)
        except Exception as error:  # JudgeError or a provider error: reported, the other items go on
            logger.exception("eval.calibration.error", extra={"item": item_id})
            message = f"{type(error).__name__}: {error}"
        comparisons.append(Comparison(item_id, rating.scores.model_dump(), rating.comment, verdict, message))
    return comparisons


def render_report(comparisons: list[Comparison], config: JudgeConfig) -> str:
    scored = [(c, c.verdict) for c in comparisons if c.verdict is not None]
    lines = [
        "# Judge calibration",
        "",
        f"Judge: {config.provider}/{config.model}, prompt {config.prompt_version}. "
        f"Items: {len(comparisons)}, scored by the judge: {len(scored)}. "
        "One person rated every item without seeing the judge's scores.",
        "",
    ]
    if scored:
        total = len(scored)
        lines += [
            "## Agreement per criterion",
            "",
            "| Criterion | Same score | At most 1 apart | Judge minus person, average |",
            "|---|---:|---:|---:|",
        ]
        for name in CRITERIA:
            gaps = [verdict.scores[name] - c.human[name] for c, verdict in scored]
            same, close = gaps.count(0), sum(abs(g) <= 1 for g in gaps)
            lines.append(f"| {name} | {same}/{total} | {close}/{total} | {sum(gaps) / total:+.1f} |")

        votes = [(_passes(c.human), verdict.passed) for c, verdict in scored]
        lines += [
            "",
            f"## Pass or fail (every criterion at least {PASS_SCORE})",
            "",
            f"Same result: {sum(human == machine for human, machine in votes)}/{total}.",
            "",
            "| | Judge: pass | Judge: fail |",
            "|---|---:|---:|",
            f"| Person: pass | {votes.count((True, True))} | {votes.count((True, False))} |",
            f"| Person: fail | {votes.count((False, True))} | {votes.count((False, False))} |",
        ]
    lines += [
        "",
        "## Items",
        "",
        f"Scores: {' / '.join(CRITERIA)}.",
        "",
        "| Item | Person | Judge |",
        "|---|---|---|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c.item_id} | {_scores(c.human)} | {_scores(c.verdict.scores) if c.verdict else 'error'} |"
        )
    lines += ["", "## Differences of 2 points or more", "", *(_differences(scored) or ["None."])]
    if failed := [c for c in comparisons if c.verdict is None]:
        lines += ["", "## Judge errors", "", *(f"- {c.item_id}: {c.error}" for c in failed)]
    return "\n".join(lines) + "\n"


def _differences(scored: list[tuple[Comparison, Verdict]]) -> list[str]:
    lines = []
    for c, verdict in scored:
        for name in CRITERIA:
            if abs(verdict.scores[name] - c.human[name]) >= 2:
                comment = f" Person: {c.comment}" if c.comment else ""
                lines.append(
                    f"- {c.item_id}, {name}: person {c.human[name]}, judge {verdict.scores[name]}. "
                    f"Judge: {verdict.reasons[name]}{comment}"
                )
    return lines


def _passes(scores: dict[str, int]) -> bool:
    return all(score >= PASS_SCORE for score in scores.values())


def _scores(scores: dict[str, int]) -> str:
    return "/".join(str(scores[name]) for name in CRITERIA)
