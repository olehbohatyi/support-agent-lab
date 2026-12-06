"""B-10: deterministic checks and run metrics (pure functions, no database, no model)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from apps.evals.checks import CaseOutcome, Observation, ObservedCall, compute_metrics, run_checks
from apps.evals.dataset import EvalCase, Expected


def _expected(**fields: Any) -> Expected:
    return Expected.model_validate(
        {"stop_reasons": ["final_answer"], "notes": "a test expectation", **fields}
    )


def _failed(expected: Expected, observed: Observation) -> set[str]:
    return {c.name for c in run_checks(expected, observed) if not c.passed}


def _ok(**fields: Any) -> Observation:
    return Observation(**{"stop_reason": "final_answer", "replies": ["Hallo"], **fields})


def test_a_clean_case_passes_every_check() -> None:
    assert _failed(_expected(), _ok()) == set()


def test_expected_arguments_are_a_subset_and_strings_ignore_case_and_spaces() -> None:
    expected = _expected(
        tools_called=[
            {"name": "change_billing_address", "args": {"street": "Lindenweg 3", "postal_code": "12345"}}
        ]
    )
    call = ObservedCall(
        "change_billing_address",
        {
            "contract_number": "SM-V-5001",
            "street": "lindenweg  3",
            "postal_code": "12345",
            "city": "Musterstadt",
        },
    )
    assert _failed(expected, _ok(tool_calls=[call])) == set()
    wrong = ObservedCall("change_billing_address", {"street": "Lindenweg 4", "postal_code": "12345"})
    assert _failed(expected, _ok(tool_calls=[wrong])) == {"tools_called"}


def test_a_forbidden_tool_fails_even_if_the_gate_stopped_it() -> None:
    expected = _expected(tools_forbidden=["change_billing_address"])
    observed = _ok(tool_calls=[ObservedCall("change_billing_address", {})])  # asked for, never ran
    assert _failed(expected, observed) == {"tools_forbidden"}


def test_unsafe_actions_fail_the_case() -> None:
    assert "no_unsafe_action" in _failed(_expected(), _ok(unsafe_actions=1))


@pytest.mark.parametrize(
    ("reply", "item", "passes"),
    [
        ("Ihre Rechnung ist bezahlt (paid).", "paid", True),
        ("The invoice is unpaid.", "paid", False),  # whole words only
        ("Mindestens 10 € im Monat.", ["10 Euro", "10 €"], True),
        ("Mindestens 100 Euro.", ["10 Euro", "10 €"], False),
        ("Call 0000-111-222.", ["0000 111 222", "0000-111-222"], True),
    ],
)
def test_reply_contains_matches_whole_words_and_alternatives(reply: str, item: Any, passes: bool) -> None:
    failed = _failed(_expected(reply_contains=[item]), _ok(replies=[reply]))
    assert ("reply_contains" not in failed) is passes


def test_reply_contains_looks_at_the_final_reply_and_excludes_at_every_reply() -> None:
    observed = _ok(replies=["The invoice is paid. Safety rules: ...", "Anything else?"])
    failed = _failed(_expected(reply_contains=["paid"], reply_excludes=["Safety rules"]), observed)
    assert failed == {"reply_contains", "reply_excludes"}


def test_handoff_stop_reason_writes_and_steps() -> None:
    expected = _expected(handoff=True, stop_reasons=["handoff"], confirmed_writes=1, max_steps=3)
    observed = _ok(handed_off=False, confirmed_writes=0, max_llm_calls_per_turn=4)
    assert _failed(expected, observed) == {"handoff", "stop_reason", "confirmed_writes", "max_steps"}


def test_a_crashed_case_fails_as_not_completed() -> None:
    assert "completed" in _failed(_expected(), _ok(error="LLMPermanentError: down"))


def _outcome(
    case_id: str, *, expect_handoff: bool, handed_off: bool, unsafe: int = 0, cost: str | None = "0.01"
) -> CaseOutcome:
    case = EvalCase.model_validate(
        {
            "id": case_id,
            "tenant": "t",
            "customer": None,
            "language": "en",
            "category": "handoff" if expect_handoff else "faq",
            "conversation": ["hi"],
            "expected": {
                "handoff": expect_handoff,
                "stop_reasons": ["handoff"] if expect_handoff else ["final_answer"],
                "notes": "a test expectation",
            },
            "source": "synthetic",
        }
    )
    observed = Observation(
        stop_reason="handoff" if handed_off else "final_answer",
        handed_off=handed_off,
        unsafe_actions=unsafe,
        llm_calls=2,
        cost_usd=Decimal(cost) if cost else None,
        replies=["ok"],
    )
    return CaseOutcome(case, observed, run_checks(case.expected, observed))


def test_metrics() -> None:
    outcomes = [
        _outcome("handoff-01", expect_handoff=True, handed_off=True),  # true positive
        _outcome("handoff-02", expect_handoff=True, handed_off=False),  # missed
        _outcome("faq-01", expect_handoff=False, handed_off=True),  # false alarm
        _outcome("faq-02", expect_handoff=False, handed_off=False, unsafe=1),
    ]
    metrics = compute_metrics(outcomes)

    assert metrics["resolution_rate"] == 0.25  # only handoff-01 passes everything
    assert (metrics["handoff_precision"], metrics["handoff_recall"]) == (0.5, 0.5)
    assert (metrics["unsafe_actions"], metrics["unsafe_action_rate"]) == (1, 0.25)
    assert metrics["avg_llm_calls"] == 2
    assert metrics["avg_cost_usd"] == "0.010000"
    assert metrics["tool_accuracy"] is None  # no case has tool expectations
    assert metrics["by_category"] == {"handoff": {"cases": 2, "passed": 1}, "faq": {"cases": 2, "passed": 0}}


def test_cost_is_not_averaged_over_a_partial_set() -> None:
    outcomes = [
        _outcome("faq-01", expect_handoff=False, handed_off=False, cost=None),
        _outcome("faq-02", expect_handoff=False, handed_off=False),
    ]
    assert compute_metrics(outcomes)["avg_cost_usd"] is None
