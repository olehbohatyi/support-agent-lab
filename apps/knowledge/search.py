"""Knowledge-base search on Postgres full-text search (PRD M5). No vector DB in P0.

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

    ``language`` (the customer's) is preferred: its articles come first, articles in other
    languages only fill the remaining slots. Without it, all languages compete on rank.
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
    hits.sort(key=lambda h: (h.language != language if language else False, -h.rank, h.doc_id))
    return hits[:k]
