"""Turn an export of support dialogues into eval candidates (PRD section 6, B-13).

Input: JSONL, one dialogue per line: {"id", "language"?, "messages": [{"role", "text"}]}.
Output: JSONL candidates in the dataset format, with the customer messages scrubbed of PII and
an empty ``expected`` for a person to label. Candidates are not valid eval cases until then:
``validate_dataset`` rejects them on purpose.

Only the customer's messages are kept: in an eval the agent's replies come from the model under
test. The export id is stored only as a hash, so whoever holds the export can trace a candidate
back. An unkeyed hash of a guessable ticket id can be reversed by trying ids, so it is not
anonymisation: production would use an HMAC with a secret key (see docs/LEARNING.md).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand, CommandError, CommandParser

from apps.evals.pii import IMPORTS_DIR, NAMES_FILE, Scrubber


class Command(BaseCommand):
    help = "Scrub PII from an exported dialogue file (JSONL) and write eval candidates with empty expected."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("export", type=Path)
        parser.add_argument(
            "--output", type=Path, required=True, help="Where to write the candidates (JSONL)."
        )
        parser.add_argument("--names", type=Path, default=NAMES_FILE, help="Name dictionary, one per line.")
        parser.add_argument("--tenant", default="", help="Tenant slug to put into every candidate.")
        parser.add_argument(
            "--prefix",
            default="import",
            help="Id prefix (lower-case letters): use a new one per import, so merged runs don't clash.",
        )

    def handle(
        self,
        *args: object,
        export: Path,
        output: Path,
        names: Path,
        tenant: str,
        prefix: str,
        **options: Any,
    ) -> None:
        if not re.fullmatch(r"[a-z]+", prefix):
            raise CommandError("--prefix must be lower-case letters (the dataset's id format)")
        if output.resolve() == export.resolve():
            raise CommandError("--output must not be the export itself")
        if not output.resolve().is_relative_to(IMPORTS_DIR.resolve()):
            # Candidates still hold the reversible id hash and whatever the rules missed.
            self.stderr.write(f"warning: {output} is outside {IMPORTS_DIR}, which is the git-ignored place")
        try:
            scrubber = Scrubber.from_file(names)
            # Iterating the file splits on newlines only (str.splitlines also splits on U+2028).
            with export.open(encoding="utf-8") as handle:
                lines = list(handle)
        except OSError as error:
            raise CommandError(str(error)) from error

        candidates: list[dict[str, Any]] = []
        totals, skipped = Counter[str](), 0
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                dialogue = json.loads(line)
                texts = [m["text"] for m in dialogue["messages"] if m["role"] == "customer"]
                if not all(isinstance(text, str) for text in texts):
                    raise TypeError("text is not a string")
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                # Only the line number: the line itself may hold personal data.
                raise CommandError(
                    f"{export.name}:{number}: not a dialogue ({type(error).__name__})"
                ) from error
            if not texts:
                skipped += 1
                continue
            conversation = []
            for text in texts:
                scrubbed = scrubber.scrub(text)
                conversation.append(scrubbed.text)
                totals.update(scrubbed.counts)
            candidates.append(
                {
                    "id": f"{prefix}-{len(candidates) + 1:02d}",
                    "tenant": tenant,
                    "customer": None,  # a labeller assigns a synthetic demo customer
                    "language": dialogue.get("language"),
                    "category": None,
                    "conversation": conversation,
                    "expected": {},
                    "source": "import",
                    "origin_sha256": hashlib.sha256(str(dialogue.get("id", number)).encode()).hexdigest(),
                }
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in candidates), encoding="utf-8"
        )
        # Counts only, never the values that were replaced.
        replaced = ", ".join(f"{name} {n}" for name, n in sorted(totals.items())) or "nothing"
        self.stdout.write(
            f"{len(candidates)} candidate(s) written to {output}; "
            f"{skipped} dialogue(s) without customer messages skipped; replaced: {replaced}"
        )
