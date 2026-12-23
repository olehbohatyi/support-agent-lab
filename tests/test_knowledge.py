"""B-07: knowledge-base loading and Postgres full-text search."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from django.core.management import CommandError, call_command

from apps.knowledge.loader import KbFormatError, load_kb
from apps.knowledge.models import KnowledgeDoc
from apps.knowledge.search import search_kb
from apps.tenants.models import Tenant
from apps.tenants.seed import KB_ROOT

ALPHA = "stadtwerke-musterstadt"
BETA = "beispiel-energie"


@pytest.fixture
def tenants(db: None) -> tuple[Tenant, Tenant]:
    alpha = Tenant.objects.create(name="Alpha", slug=ALPHA)
    beta = Tenant.objects.create(name="Beta", slug=BETA)
    load_kb(alpha, KB_ROOT / ALPHA)
    load_kb(beta, KB_ROOT / BETA)
    return alpha, beta


def _write(directory: Path, name: str, text: str) -> None:
    (directory / name).write_text(text, encoding="utf-8")


# --- loading -----------------------------------------------------------------------------------


def test_load_kb_upserts_by_path(db: None, tmp_path: Path) -> None:
    tenant = Tenant.objects.create(name="T", slug="t")
    _write(tmp_path, "a.de.md", "# Titel\n\nText eins.")
    _write(tmp_path, "a.en.md", "# Title\n\nText one.")

    first = load_kb(tenant, tmp_path)
    _write(tmp_path, "a.en.md", "# New title\n\nText two.")
    second = load_kb(tenant, tmp_path)

    assert (first.created, first.updated) == (2, 0)
    assert (second.created, second.updated) == (0, 2)
    doc = KnowledgeDoc.objects.for_tenant(tenant).get(source_path="a.en.md")
    assert (doc.title, doc.body, doc.language) == ("New title", "Text two.", "en")
    assert doc.search_vector is not None


def test_prune_deletes_docs_whose_file_is_gone(db: None, tmp_path: Path) -> None:
    tenant = Tenant.objects.create(name="T", slug="t")
    _write(tmp_path, "a.de.md", "# A\n\nx")
    _write(tmp_path, "b.de.md", "# B\n\ny")
    load_kb(tenant, tmp_path)
    (tmp_path / "b.de.md").unlink()

    assert load_kb(tenant, tmp_path).deleted == 0  # without --prune nothing is deleted
    assert load_kb(tenant, tmp_path, prune=True).deleted == 1
    assert list(KnowledgeDoc.objects.for_tenant(tenant).values_list("source_path", flat=True)) == ["a.de.md"]


@pytest.mark.parametrize(
    ("name", "text"),
    [("a.md", "# A\n\nx"), ("a.fr.md", "# A\n\nx"), ("a.de.md", "No heading\n\nx")],
)
def test_badly_formed_files_are_rejected(db: None, tmp_path: Path, name: str, text: str) -> None:
    tenant = Tenant.objects.create(name="T", slug="t")
    _write(tmp_path, name, text)
    with pytest.raises(KbFormatError):
        load_kb(tenant, tmp_path)
    assert not KnowledgeDoc.objects.exists()


def test_load_kb_command(db: None) -> None:
    Tenant.objects.create(name="Alpha", slug=ALPHA)
    out = StringIO()
    call_command("load_kb", ALPHA, str(KB_ROOT / ALPHA), stdout=out)
    assert "12 created" in out.getvalue()
    with pytest.raises(CommandError):
        call_command("load_kb", "nope", str(KB_ROOT / ALPHA))


# --- search ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Wie kann ich meinen Zählerstand mitteilen?", "zaehlerstand.de.md"),
        ("How do I submit a meter reading?", "meter-reading.en.md"),
        ("Kann ich meinen Abschlag senken?", "abschlag.de.md"),
        ("Can I change my monthly installment?", "installment.en.md"),
        ("Welche Kündigungsfrist habe ich?", "kuendigung.de.md"),
        ("How much notice do I need to cancel?", "cancellation.en.md"),
        ("Es riecht nach Gas, was tun?", "stoerung.de.md"),
        ("I am moving to a new flat", "moving.en.md"),
        ("Wann wird abgebucht?", "zahlung.de.md"),
    ],
)
def test_search_finds_the_article_in_german_and_english(
    tenants: tuple[Tenant, Tenant], question: str, expected: str
) -> None:
    alpha, _ = tenants
    hits = search_kb(alpha, question, language=expected.split(".")[-2])
    assert hits, f"nothing found for {question!r}"
    assert hits[0].source_path == expected


def test_search_only_returns_the_tenants_own_articles(tenants: tuple[Tenant, Tenant]) -> None:
    alpha, beta = tenants
    alpha_ids = set(KnowledgeDoc.objects.for_tenant(alpha).values_list("id", flat=True))
    beta_hits = search_kb(beta, "Abschlag anpassen", k=10)

    assert beta_hits
    assert not {h.doc_id for h in beta_hits} & alpha_ids
    assert "viermal" in beta_hits[0].body  # Beispiel Energie's own rule, not Musterstadt's


@pytest.mark.parametrize("query", ["", "   ", "und der die", "'; DROP TABLE x; --", "a & b | !c"])
def test_queries_without_matches_return_nothing_and_do_not_fail(
    tenants: tuple[Tenant, Tenant], query: str
) -> None:
    alpha, _ = tenants
    assert search_kb(alpha, query) == []


def test_the_customers_language_comes_first(tenants: tuple[Tenant, Tenant]) -> None:
    alpha, _ = tenants
    # "gas" matches the English article too; a German customer gets the German one first.
    assert search_kb(alpha, "Gas", language="de")[0].source_path == "stoerung.de.md"
    assert search_kb(alpha, "Gas", language="en")[0].source_path == "outage.en.md"


@pytest.mark.parametrize(
    ("question", "profile", "expected"),
    [
        # A German keyword in an English message: only the German article knows "Abschlag".
        ("is my Abschlag due on the 1st, and what is the lowest I can set it to?", "en", "abschlag.de.md"),
        # An English message with a German profile.
        ("How do I change my monthly installment?", "de", "installment.en.md"),
    ],
)
def test_a_clearly_better_match_in_the_other_language_is_found(
    tenants: tuple[Tenant, Tenant], question: str, profile: str, expected: str
) -> None:
    alpha, _ = tenants
    assert search_kb(alpha, question, language=profile)[0].source_path == expected


def test_a_slightly_better_match_in_the_other_language_does_not_win(tenants: tuple[Tenant, Tenant]) -> None:
    alpha, _ = tenants
    question = "how much notice do I need for the Kündigung? i signed up last year"
    ranked = [h.source_path for h in search_kb(alpha, question)]
    assert ranked.index("kuendigung.de.md") < ranked.index("cancellation.en.md")
    assert search_kb(alpha, question, language="en")[0].source_path == "cancellation.en.md"


def test_top_k_is_respected(tenants: tuple[Tenant, Tenant]) -> None:
    alpha, _ = tenants
    assert len(search_kb(alpha, "Zählerstand Abschlag Umzug Zahlung Kündigung Störung", k=2)) == 2


def test_prune_refuses_an_empty_directory(db: None, tmp_path: Path) -> None:
    tenant = Tenant.objects.create(name="T", slug="t")
    _write(tmp_path, "a.de.md", "# A\n\nx")
    load_kb(tenant, tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(KbFormatError):
        load_kb(tenant, empty, prune=True)
    assert KnowledgeDoc.objects.for_tenant(tenant).count() == 1


@pytest.mark.parametrize("follow_up", ["ja", "danke", "ok, und?"])
def test_short_follow_ups_find_nothing(tenants: tuple[Tenant, Tenant], follow_up: str) -> None:
    # Known limit (ADR-009): only the latest message is searched, and these are stop words.
    alpha, _ = tenants
    assert search_kb(alpha, follow_up, language="de") == []
