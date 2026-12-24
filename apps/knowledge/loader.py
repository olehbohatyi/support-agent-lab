"""Load a tenant's markdown FAQ into KnowledgeDoc (ADR-009).

File convention: ``<name>.<lang>.md`` (``zaehlerstand.de.md``, ``meter-reading.en.md``), the
first ``# `` heading is the title, the rest is the body. Files are upserted by their path
relative to the directory, so re-running the loader updates documents instead of duplicating.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from django.contrib.postgres.search import SearchVector
from django.db import transaction
from django.db.models import Value

from apps.knowledge.models import KnowledgeDoc, Language
from apps.tenants.models import Tenant

# Postgres text-search configuration per document language: stemming and stop words.
FTS_CONFIG: dict[str, str] = {Language.DE: "german", Language.EN: "english"}


class KbFormatError(ValueError):
    pass


@dataclass(frozen=True)
class LoadResult:
    created: int
    updated: int
    deleted: int


@dataclass(frozen=True)
class ParsedDoc:
    source_path: str
    language: str
    title: str
    body: str


def parse_file(path: Path, root: Path) -> ParsedDoc:
    suffixes = path.suffixes
    language = suffixes[-2].lstrip(".") if len(suffixes) >= 2 else ""
    if language not in FTS_CONFIG:
        raise KbFormatError(f"{path.name}: name it <name>.de.md or <name>.en.md")
    text = path.read_text(encoding="utf-8").strip()
    first, _, rest = text.partition("\n")
    if not first.startswith("# "):
        raise KbFormatError(f"{path.name}: the first line must be a '# Title' heading")
    return ParsedDoc(
        source_path=path.relative_to(root).as_posix(),
        language=language,
        title=first[2:].strip(),
        body=rest.strip(),
    )


@transaction.atomic
def load_kb(tenant: Tenant, directory: Path, *, prune: bool = False) -> LoadResult:
    """Upsert every ``*.md`` under ``directory`` for the tenant; ``prune`` deletes docs whose file is gone."""
    root = directory.resolve()
    if not root.is_dir():
        raise KbFormatError(f"{directory} is not a directory")
    parsed = [parse_file(p, root) for p in sorted(root.rglob("*.md"))]

    docs = KnowledgeDoc.objects.for_tenant(tenant)
    created = updated = 0
    for doc in parsed:
        obj, was_created = docs.update_or_create(
            tenant=tenant,
            source_path=doc.source_path,
            defaults={"title": doc.title, "body": doc.body, "language": doc.language},
        )
        created += was_created
        updated += not was_created
        # The title weighs more than the body (A > B) in the ranking.
        config = Value(FTS_CONFIG[doc.language])
        docs.filter(pk=obj.pk).update(
            search_vector=SearchVector("title", weight="A", config=config)
            + SearchVector("body", weight="B", config=config)
        )

    deleted = 0
    if prune and not parsed:
        # A wrong or empty directory would otherwise delete the tenant's whole knowledge base.
        raise KbFormatError(f"{directory} has no .md files; refusing to prune everything")
    if prune:
        stale = docs.exclude(source_path="").exclude(source_path__in=[d.source_path for d in parsed])
        deleted, _ = stale.delete()
    return LoadResult(created=created, updated=updated, deleted=deleted)
