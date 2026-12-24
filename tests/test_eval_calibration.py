"""B-33: judge calibration — files, agreement with manual ratings, and the command."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from django.core.management import CommandError, call_command

from apps.agent.llm.base import LLMResponse
from apps.agent.llm.fake import FakeProvider, fake_text, fake_tool_call
from apps.evals import runner
from apps.evals.calibration import (
    CalibrationError,
    compare_with_ratings,
    load_items,
    load_ratings,
    render_report,
)
from apps.evals.judge import CRITERIA, JudgeConfig

ITEMS = Path(__file__).resolve().parent.parent / "evals" / "calibration" / "items.jsonl"
CONFIG = JudgeConfig(provider="fake", model="judge-model", prompt_version="v2")


def _item(item_id: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "language": "en",
        "ideal": "Says the invoice is paid.",
        "turns": [["Is it paid?", "Yes, it is."]],
        "tool_results": [],
        "kb_articles": [],
        "system_facts": [],
    }


def _rating(item_id: str, scores: tuple[int, int, int, int], comment: str = "") -> dict[str, Any]:
    return {"id": item_id, "scores": dict(zip(CRITERIA, scores, strict=True)), "comment": comment}


def _verdict(*scores: int) -> LLMResponse:
    pairs = zip(CRITERIA, scores, strict=True)
    return fake_tool_call("record_verdict", {n: {"score": s, "reason": f"{n} reason."} for n, s in pairs})


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    items = _write(tmp_path / "items.jsonl", [_item("a"), _item("b"), _item("c")])
    ratings = _write(
        tmp_path / "ratings.jsonl",
        [
            _rating("a", (5, 5, 5, 5)),
            _rating("b", (4, 2, 5, 5), "Invented a date."),
            _rating("c", (5, 5, 3, 1)),
        ],
    )
    return items, ratings


def test_the_report_counts_agreement_per_criterion_and_per_verdict(files: tuple[Path, Path]) -> None:
    provider = FakeProvider.scripted([_verdict(5, 5, 4, 5), _verdict(4, 4, 5, 5), _verdict(5, 5, 3, 1)])
    report = render_report(
        compare_with_ratings(load_items(files[0]), load_ratings(files[1]), provider, CONFIG), CONFIG
    )

    assert "| grounding | 3/3 | 3/3 | +0.0 |" in report
    assert "| no_invented_facts | 2/3 | 2/3 | +0.7 |" in report  # the judge was milder on b
    assert "| tone | 2/3 | 3/3 | -0.3 |" in report
    assert "Same result: 2/3." in report
    assert "| Person: pass | 1 | 0 |" in report
    assert "| Person: fail | 1 | 1 |" in report  # b passed the judge, but not the person
    assert (
        "- b, no_invented_facts: person 2, judge 4. Judge: no_invented_facts reason. Person: Invented a date."
        in report
    )
    assert "## Judge errors" not in report


def test_a_judge_failure_is_reported_and_left_out_of_the_agreement(files: tuple[Path, Path]) -> None:
    provider = FakeProvider.scripted([_verdict(5, 5, 5, 5), fake_text("Looks fine."), _verdict(5, 5, 3, 1)])
    comparisons = compare_with_ratings(load_items(files[0]), load_ratings(files[1]), provider, CONFIG)
    report = render_report(comparisons, CONFIG)

    assert "Items: 3, scored by the judge: 2." in report
    assert "| tone | 2/2 | 2/2 | +0.0 |" in report
    assert "| b | 4/2/5/5 | error |" in report
    assert "- b: JudgeError: the judge did not call record_verdict" in report


def test_unusable_files_are_rejected(files: tuple[Path, Path], tmp_path: Path) -> None:
    items, _ = files
    out_of_range = _write(tmp_path / "bad.jsonl", [_rating("a", (6, 5, 5, 5))])
    with pytest.raises(CalibrationError, match=r"bad\.jsonl, line 1"):
        load_ratings(out_of_range)
    with pytest.raises(CalibrationError, match="repeated id 'a'"):
        load_items(_write(tmp_path / "twice.jsonl", [_item("a"), _item("a")]))
    incomplete = _write(tmp_path / "two.jsonl", [_rating("a", (5, 5, 5, 5)), _rating("b", (5, 5, 5, 5))])
    provider = FakeProvider.scripted([])
    with pytest.raises(CalibrationError, match="exactly one rating: c"):
        compare_with_ratings(load_items(items), load_ratings(incomplete), provider, CONFIG)
    assert provider.calls == []  # checked before any paid call


def test_the_command_writes_the_report(files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    items, ratings = files
    provider = FakeProvider.scripted([_verdict(5, 5, 5, 5)] * 3)
    monkeypatch.setattr(runner, "provider_by_name", lambda name: provider)
    paths = ["--items", str(items), "--ratings", str(ratings)]
    output = items.parent / "report.md"

    call_command(
        "calibrate_judge", *paths, "--judge-provider", "fake", "--output", str(output), stdout=StringIO()
    )

    assert "Judge: fake/fake-model, prompt v2." in output.read_text(encoding="utf-8")
    with pytest.raises(CommandError, match="no judge"):
        call_command("calibrate_judge", *paths, "--judge-provider", "", stdout=StringIO())


def test_the_committed_items_are_valid_and_carry_no_scores() -> None:
    items = load_items(ITEMS)
    assert len(items) == 10
    assert all(item.turns and item.ideal for item in items.values())
    # The person who rates the items reads this file's content: a judge's opinion must not be in it.
    assert not {"scores", "judge", "reasons"} & {
        key for line in ITEMS.read_text(encoding="utf-8").splitlines() for key in json.loads(line)
    }
