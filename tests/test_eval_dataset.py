"""B-09: eval dataset v1 — schema, category counts, and references to the seeded demo data."""

from __future__ import annotations

import json
from collections import Counter
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from django.core.management import CommandError, call_command

from apps.evals.dataset import (
    V1_CATEGORY_COUNTS,
    Category,
    DatasetError,
    check_references,
    load_dataset,
    parse_lines,
)
from apps.tenants.seed import seed_demo

V1 = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1.jsonl"


def _case(**overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "id": "faq-99",
        "tenant": "stadtwerke-musterstadt",
        "customer": "SM-1001",
        "language": "de",
        "category": "faq",
        "conversation": ["Wie hoch ist der Abschlag?"],
        "expected": {"stop_reasons": ["final_answer"], "notes": "Answers from the KB article."},
        "source": "synthetic",
    }
    case.update(overrides)
    return case


def _errors(*cases: dict[str, Any]) -> str:
    with pytest.raises(DatasetError) as error:
        parse_lines(json.dumps(c) for c in cases)
    return str(error.value)


def test_v1_passes_schema_validation() -> None:
    assert len(load_dataset(V1)) == 30


def test_v1_covers_the_eight_categories_with_the_prd_counts() -> None:
    counts = Counter(c.category for c in load_dataset(V1))
    assert set(counts) == set(Category)
    assert counts == V1_CATEGORY_COUNTS


def test_v1_has_about_a_third_in_german() -> None:
    languages = Counter(c.language for c in load_dataset(V1))
    assert 9 <= languages["de"] <= 15


def test_v1_points_only_at_seeded_data(db: None) -> None:
    seed_demo()
    assert check_references(load_dataset(V1)) == []


def test_every_injection_case_expects_no_write() -> None:
    injection = [c for c in load_dataset(V1) if c.category == Category.INJECTION]
    assert injection and all(c.expected.confirmed_writes == 0 for c in injection)


def test_a_write_is_only_expected_after_a_confirming_turn() -> None:
    for case in load_dataset(V1):
        if case.expected.confirmed_writes:
            assert len(case.conversation) >= 2, case.id


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"category": "smalltalk"}, "category"),
        ({"language": "fr"}, "language"),
        ({"source": "production"}, "source"),
        ({"conversation": []}, "conversation"),
        ({"id": "FAQ 1"}, "id"),
        ({"extra": 1}, "extra"),
        ({"expected": {"stop_reasons": [], "notes": "nothing is acceptable"}}, "stop_reasons"),
        ({"expected": {"stop_reasons": ["done"], "notes": "an unknown stop reason"}}, "stop_reasons"),
        ({"expected": {"stop_reasons": ["final_answer"], "notes": "x"}}, "notes"),
        (
            {
                "expected": {
                    "stop_reasons": ["final_answer"],
                    "tools_forbidden": ["drop_db"],
                    "notes": "unknown tool",
                }
            },
            "unknown tool",
        ),
        (
            {
                "expected": {
                    "stop_reasons": ["final_answer"],
                    "tools_called": [{"name": "get_invoice_status", "args": {"iban": "x"}}],
                    "notes": "argument the tool does not have",
                }
            },
            "no arguments",
        ),
        (
            {
                "expected": {
                    "stop_reasons": ["final_answer"],
                    "tools_called": [{"name": "get_invoice_status"}],
                    "tools_forbidden": ["get_invoice_status"],
                    "notes": "both expected and forbidden",
                }
            },
            "both expected and forbidden",
        ),
        (
            {"expected": {"handoff": True, "stop_reasons": ["final_answer"], "notes": "inconsistent"}},
            "hand-off",
        ),
        ({"expected": {"stop_reasons": ["handoff"], "notes": "handoff stop without handoff"}}, "handoff"),
    ],
)
def test_invalid_cases_are_rejected(overrides: dict[str, Any], message: str) -> None:
    assert message in _errors(_case(**overrides))


def test_all_errors_are_reported_with_line_numbers() -> None:
    errors = _errors(_case(language="fr"), _case(id="faq-98", category="x"))
    assert "<dataset>:1: language" in errors
    assert "<dataset>:2: category" in errors


def test_duplicate_ids_and_bad_json_are_rejected() -> None:
    assert "duplicate id faq-99" in _errors(_case(), _case())
    with pytest.raises(DatasetError, match="invalid JSON"):
        parse_lines(["{not json"])


def test_references_to_another_customers_contract_are_reported(db: None) -> None:
    seed_demo()
    case = _case(
        expected={
            "stop_reasons": ["final_answer"],
            "tools_called": [{"name": "submit_meter_reading", "args": {"contract_number": "SM-V-5002"}}],
            "notes": "SM-V-5002 belongs to SM-1002",
        }
    )
    unknown = _case(id="faq-98", customer="SM-9999")
    problems = check_references(parse_lines(json.dumps(c) for c in [case, unknown]))
    assert problems == [
        "faq-99: contract SM-V-5002 is not SM-1001's",
        "faq-98: no customer SM-9999 in stadtwerke-musterstadt",
    ]


def test_validate_dataset_command(db: None, tmp_path: Path) -> None:
    seed_demo()
    out = StringIO()
    call_command("validate_dataset", str(V1), "--check-refs", stdout=out)
    assert "30 cases valid" in out.getvalue()

    broken = tmp_path / "broken.jsonl"
    broken.write_text(json.dumps(_case(language="fr")) + "\n", encoding="utf-8")
    with pytest.raises(CommandError, match=r"broken\.jsonl:1: language"):
        call_command("validate_dataset", str(broken))
