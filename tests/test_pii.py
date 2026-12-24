"""B-13: the PII scrubber and import_conversations."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from django.core.management import CommandError, call_command

from apps.evals.pii import Scrubber

DEMO_EXPORT = Path(__file__).resolve().parent.parent / "evals" / "imports" / "demo_export.jsonl"


@pytest.fixture
def scrubber() -> Scrubber:
    return Scrubber.from_file()


@pytest.mark.parametrize(
    "text",
    [
        "erika.mustermann@example.com",
        "Erika.Mustermann+strom@mail.example.co.uk",
    ],
)
def test_emails_are_replaced(scrubber: Scrubber, text: str) -> None:
    result = scrubber.scrub(f"Schreiben Sie an {text} bitte.")
    assert result.text == "Schreiben Sie an <EMAIL> bitte."
    assert result.counts == {"<EMAIL>": 1}


@pytest.mark.parametrize(
    "phone",
    [
        "0152 12345678",
        "030/1234567",
        "+49 (0)30 1234567",
        "+49 152 1234 5678",
        "0049 30 1234567",
        "0221-123456",
    ],
)
def test_phone_numbers_are_replaced(scrubber: Scrubber, phone: str) -> None:
    assert scrubber.scrub(f"Rufen Sie mich an: {phone}.").text == "Rufen Sie mich an: <PHONE>."


@pytest.mark.parametrize(
    "iban",
    [
        "DE89 3704 0044 0532 0130 00",
        "DE89370400440532013000",
        "de89 3704 0044 0532 0130 00",
        "GB29 NWBK 6016 1331 9268 19",
        "NO93 8601 1117 947",
    ],
)
def test_ibans_are_replaced_not_mistaken_for_phones(scrubber: Scrubber, iban: str) -> None:
    result = scrubber.scrub(f"Bitte von {iban} abbuchen.")
    assert result.text == "Bitte von <IBAN> abbuchen."
    assert result.counts == {"<IBAN>": 1}


def test_account_numbers_and_names_are_replaced(scrubber: Scrubber) -> None:
    result = scrubber.scrub("Max Mustermann, Kunde SM-1002, Vertrag SM-V-5002, Zähler MZ-000102.")
    assert (
        result.text
        == "<NAME> <NAME>, Kunde <ACCOUNT_NUMBER>, Vertrag <ACCOUNT_NUMBER>, Zähler <ACCOUNT_NUMBER>."
    )


def test_a_name_after_a_salutation_is_replaced_even_outside_the_dictionary(scrubber: Scrubber) -> None:
    assert scrubber.scrub("Guten Tag Frau Kowalczyk, danke!").text == "Guten Tag Frau <NAME>, danke!"
    assert scrubber.scrub("Thanks, Mr. Okafor").text == "Thanks, Mr. <NAME>"


def test_ordinary_numbers_and_words_stay(scrubber: Scrubber) -> None:
    text = "Abschlag 84,20 €, Zählerstand 04711 kWh, ab 01.12.2026, PLZ 12345, Hotline 0800."
    assert scrubber.scrub(text).text == text
    # Lower case words that look like a name or an IBAN prefix are not touched.
    assert (
        scrubber.scrub("max. 10 Euro, see case ab12 test case").text
        == "max. 10 Euro, see case ab12 test case"
    )


def test_addresses_are_not_scrubbed(scrubber: Scrubber) -> None:
    # A known gap (docs/EVALS.md): street addresses need NER, not a regex. This test pins it down.
    assert scrubber.scrub("Lindenallee 4, 12345 Musterstadt").text == "Lindenallee 4, 12345 Musterstadt"


def test_import_writes_scrubbed_candidates_with_empty_expected(tmp_path: Path) -> None:
    target = tmp_path / "candidates.jsonl"
    out = StringIO()
    call_command(
        "import_conversations", str(DEMO_EXPORT), "--output", str(target), "--tenant", "t", stdout=out
    )

    candidates = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert [c["id"] for c in candidates] == ["import-01", "import-02", "import-03"]
    assert all(c["expected"] == {} and c["customer"] is None and c["tenant"] == "t" for c in candidates)
    # Only customer messages: the agent's "Gern, Frau Mustermann" is dropped.
    assert len(candidates[0]["conversation"]) == 2
    written = target.read_text(encoding="utf-8")
    for secret in ("Mustermann", "SM-1001", "0152", "@example", "DE89", "ticket-7781", "+49"):
        assert secret not in written
    # The summary has counts only, not the replaced values.
    assert "1 dialogue(s) without customer messages skipped" in out.getvalue()
    assert "<IBAN> 1" in out.getvalue() and "Mustermann" not in out.getvalue()


def test_candidates_are_not_valid_cases_until_labelled(tmp_path: Path) -> None:
    target = tmp_path / "candidates.jsonl"
    call_command("import_conversations", str(DEMO_EXPORT), "--output", str(target), stdout=StringIO())
    with pytest.raises(CommandError):
        call_command("validate_dataset", str(target), stdout=StringIO())


def test_a_broken_line_is_reported_without_its_content(tmp_path: Path) -> None:
    export = tmp_path / "export.jsonl"
    export.write_text('{"id": "x", "messages": [{"text": "Erika Mustermann"}]}\n', encoding="utf-8")
    with pytest.raises(CommandError, match=r"export.jsonl:1: not a dialogue \(KeyError\)") as error:
        call_command("import_conversations", str(export), "--output", str(tmp_path / "o.jsonl"))
    assert "Mustermann" not in str(error.value)


def test_a_dictionary_name_is_replaced_as_a_whole_capitalised_word_only(scrubber: Scrubber) -> None:
    # Intentional over-redaction: "Weber" goes even when it is a weaver, "webern" stays.
    assert scrubber.scrub("Weber, Webereien, webern").text == "<NAME>, Webereien, webern"


def test_import_rejects_bad_input_cleanly(tmp_path: Path) -> None:
    export = tmp_path / "export.jsonl"
    export.write_text('{"id": "x", "messages": [{"role": "customer", "text": null}]}\n', encoding="utf-8")
    with pytest.raises(CommandError, match=r"export.jsonl:1: not a dialogue \(TypeError\)"):
        call_command("import_conversations", str(export), "--output", str(tmp_path / "o.jsonl"))
    with pytest.raises(CommandError, match="must not be the export itself"):
        call_command("import_conversations", str(export), "--output", str(export))
    with pytest.raises(CommandError, match="--prefix"):
        call_command(
            "import_conversations", str(export), "--output", str(tmp_path / "o.jsonl"), "--prefix", "A1"
        )


def test_prefix_and_the_outside_location_warning(tmp_path: Path) -> None:
    target, err = tmp_path / "c.jsonl", StringIO()
    call_command(
        "import_conversations",
        str(DEMO_EXPORT),
        "--output",
        str(target),
        "--prefix",
        "batch",
        stdout=StringIO(),
        stderr=err,
    )
    assert json.loads(target.read_text(encoding="utf-8").splitlines()[0])["id"] == "batch-01"
    assert "outside" in err.getvalue()
