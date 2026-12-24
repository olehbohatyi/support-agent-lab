"""PII scrubber for turning exported dialogues into eval candidates (PRD section 6, B-13).

Rule-based on purpose: every replacement can be explained and tested, nothing leaves the
machine, and a missed pattern is a bug with a test, not a model's judgement call. It replaces:

- e-mail addresses -> <EMAIL>
- IBANs (any country, any case, with or without spaces) -> <IBAN>
- account numbers of the demo CRM (customer, contract, meter, invoice: SM-1001, SM-V-5001,
  MZ-000101) -> <ACCOUNT_NUMBER>
- phone numbers (German national and international formats) -> <PHONE>
- names from a dictionary, and any capitalised word after a salutation (Herr, Frau, Mr ...)
  -> <NAME>

The rules err on the side of removing too much: an over-redacted eval case is still usable,
a leaked IBAN is not. Not covered: street addresses, dates of birth, free-form names that are
not in the dictionary. A real pipeline would add an NER model and a human check before any
data leaves the export (see docs/EVALS.md).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from django.conf import settings

NAMES_FILE = Path(settings.BASE_DIR) / "evals" / "pii_names.txt"
IMPORTS_DIR = Path(settings.BASE_DIR) / "evals" / "imports"  # git-ignored except the demo export

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Country code, 2 check digits, then 11-30 alphanumerics, optionally in groups of four.
# The checksum is not verified: a mistyped IBAN is still personal data.
# Any case (customers type "de89 3704 ..."); a match needs _MIN_IBAN_DIGITS digits, so text like
# "ab12 test case" is not taken for an IBAN.
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b", re.IGNORECASE)
_MIN_IBAN_DIGITS = 10  # the shortest IBAN (Norway, 15 characters) has 13
_ACCOUNT_NUMBER = re.compile(r"\b[A-Z]{2}(?:-[A-Z])?-\d{4,8}\b")
# +49 / 0049 / 0 prefix, then digit groups split by spaces, slashes, dashes or brackets.
_PHONE = re.compile(r"(?<![\w+])(?:\+\d{1,3}|00\d{1,3}|0)[\s/-]?\(?\d{1,5}\)?(?:[\s/-]?\d{2,}){1,4}(?!\w)")
_MIN_PHONE_DIGITS = 6  # shorter digit runs starting with 0 are meter readings, postcodes and the like
_SALUTATION = re.compile(r"\b(Herrn?|Frau|Hr\.|Fr\.|Mr\.?|Mrs\.?|Ms\.?)\s+[A-ZÄÖÜ][\wäöüß-]+")


@dataclass
class Scrubbed:
    text: str
    counts: Counter[str] = field(default_factory=Counter)  # placeholder -> how many replaced


class Scrubber:
    def __init__(self, names: Iterable[str]) -> None:
        words = sorted({n.strip() for n in names if n.strip()}, key=len, reverse=True)
        # Longest first, so "Mustermann-Schulz" wins over "Mustermann".
        self._names = re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b") if words else None

    @classmethod
    def from_file(cls, path: Path = NAMES_FILE) -> Scrubber:
        lines = path.read_text(encoding="utf-8").splitlines()
        return cls(line for line in lines if not line.startswith("#"))

    def scrub(self, text: str) -> Scrubbed:
        counts: Counter[str] = Counter()

        def sub(pattern: re.Pattern[str], placeholder: str, value: str) -> str:
            value, n = pattern.subn(placeholder, value)
            counts[placeholder] += n
            return value

        # Order matters: e-mails and IBANs contain digit runs the phone rule would also match.
        text = sub(_EMAIL, "<EMAIL>", text)

        def iban(match: re.Match[str]) -> str:
            if sum(c.isdigit() for c in match.group()) < _MIN_IBAN_DIGITS:
                return match.group()
            counts["<IBAN>"] += 1
            return "<IBAN>"

        text = _IBAN.sub(iban, text)
        text = sub(_ACCOUNT_NUMBER, "<ACCOUNT_NUMBER>", text)

        def phone(match: re.Match[str]) -> str:
            if sum(c.isdigit() for c in match.group()) < _MIN_PHONE_DIGITS:
                return match.group()
            counts["<PHONE>"] += 1
            return "<PHONE>"

        text = _PHONE.sub(phone, text)

        def salutation(match: re.Match[str]) -> str:
            counts["<NAME>"] += 1
            return f"{match.group(1)} <NAME>"

        text = _SALUTATION.sub(salutation, text)
        if self._names is not None:
            text = sub(self._names, "<NAME>", text)
        return Scrubbed(text, +counts)  # unary plus drops zero counts
