"""Which language the fixed replies use: German or English, decided from the customer's messages.

The model picks its own language, but the texts the service writes itself (the confirmation
question, "your change is saved", the hand-off message) need a language too, also when no model is
called. The profile language alone is wrong for a customer who writes in the other one.

Common words are counted instead of using a detection library: there are only two languages, and
chat messages ("yes", "bill wrong??") are too short for statistical detectors.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

Language = Literal["de", "en"]


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Words that belong to one language only. Left out on purpose: words that exist in both ("in", "die",
# "was", "will", "also", "hat", "meter", "hi") and "neue", which is common in street names.
_GERMAN = _words(
    "ich mir mich mein meine meinen meiner wir uns unser der das den dem ein eine einen einer und oder "
    "aber ist sind nicht kein keine wie wann warum wo wer kann konnen mochte bitte danke hallo guten "
    "ja nein sie ihr ihre fur mit auf zu zum zur von vom bei nach heute noch schon wenn dass habe haben "
    "wird zahler zahlerstand rechnung rechnungsadresse vertrag adresse anschrift "
    "rechnungsanschrift andern"
)
_ENGLISH = _words(
    "i my me we our the a and or but is are not no yes how what when why where who can could would "
    "please thanks thank hello you your it this that these for with to of from at on do does did "
    "don have has if there still new change address bill invoice reading contract wrong want need"
)
# A lead this big in the newest message decides alone; "Ja" or
# "Auf der Heide 3" does not.
_CLEAR_LEAD = 3


def _score(text: str) -> int:
    """Positive: more English words. Negative: more German words."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    words = re.findall(r"[a-zß]+", "".join(c for c in decomposed if not unicodedata.combining(c)))
    return sum((w in _ENGLISH) - (w in _GERMAN) for w in words)


def reply_language(messages: Sequence[str], profile: str | None) -> Language:
    """``messages``: the customer's messages, oldest first. ``profile``: used when they do not tell."""
    newest = _score(messages[-1]) if messages else 0
    score = newest if abs(newest) >= _CLEAR_LEAD else sum(_score(m) for m in messages)
    if score:
        return "en" if score > 0 else "de"
    return "en" if profile == "en" else "de"
