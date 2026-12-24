"""Knowledge-base search on Postgres full-text search, no vector database (ADR-009).

A customer question is natural language ("Wie kann ich meinen Zählerstand mitteilen?"), and
``plainto_tsquery`` ANDs every word: one word missing from the article and nothing matches.
So the query is rewritten to OR the stemmed words; ``ts_rank_cd`` then ranks articles that
match more (and title) words higher. Each language is searched with its own configuration,
because a German question must be stemmed by the German dictionary to hit German articles.
"""

from __future__ import annotations

from dataclasses import dataclass

from django.contrib.postgres.search import SearchQuery, SearchRank
from django.db.models import F

from apps.knowledge.loader import FTS_CONFIG
from apps.knowledge.models import KnowledgeDoc
from apps.tenants.models import Tenant

# How much an article in the customer's language is preferred. Enough to win a near tie between an
# article and its translation, not enough to hide a clearly better match: customers mix languages
# ("is my Abschlag due on the 1st?"), and the profile may name the other one.
LANGUAGE_BOOST = 1.5


class AnyWordQuery(SearchQuery):
    """``to_tsquery(cfg, replace(plainto_tsquery(cfg, q)::text, ' & ', ' | '))``: match any stem.

    A SearchQuery subclass, so ``search_vector=...`` uses it as is (and the GIN index applies)
    instead of wrapping it in another plainto_tsquery.
    """

    def __init__(self, text: str, config: str) -> None:
        super().__init__(text, config=config)
        # %(expressions)s renders as "<config>, <text>"; the config comes from FTS_CONFIG, never from input.
        self.template = (
            f"to_tsquery('{config}'::regconfig, "
            "replace(plainto_tsquery(%(expressions)s)::text, ' & ', ' | '))"
        )


@dataclass(frozen=True)
class KbHit:
    doc_id: int
    title: str
    body: str
    language: str
    source_path: str
    rank: float


def search_kb(tenant: Tenant, query: str, *, k: int = 3, language: str | None = None) -> list[KbHit]:
    """Top-k articles of this tenant for the question, best first. Empty if nothing matches.

    Articles in ``language`` (the customer's) get their rank multiplied by LANGUAGE_BOOST for the
    ordering. Without it, all languages compete on rank alone.
    """
    if not query.strip():
        return []
    hits: list[KbHit] = []
    for doc_language, config in FTS_CONFIG.items():
        tsquery = AnyWordQuery(query, config)
        rows = (
            KnowledgeDoc.objects.for_tenant(tenant)
            .filter(language=doc_language)
            .annotate(rank=SearchRank(F("search_vector"), tsquery, cover_density=True))
            .filter(search_vector=tsquery)
            .order_by("-rank", "id")[:k]
        )
        hits.extend(KbHit(d.pk, d.title, d.body, d.language, d.source_path, float(d.rank)) for d in rows)

    def order(hit: KbHit) -> tuple[float, int]:
        return -hit.rank * (LANGUAGE_BOOST if hit.language == language else 1), hit.doc_id

    hits.sort(key=order)
    return hits[:k]
