"""The corpus graph built by code, from catalog facts and literal document text only.

Lineage and regulation links come from the verified extractors (each re-checked against its
document). Structure edges state what the catalog records (a document's versions, a version's
headings, owner and source system) or what a version's text literally names (another document's
ID). Nothing is inferred by a model.
"""

import re
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from app.ingestion.models import QUOTABLE, BlockKind, ParsedDocument
from app.knowledge_graph.lineage import extract_lineage
from app.knowledge_graph.models import GraphLink, verify_link
from app.knowledge_graph.regulation_links import RegulationIndex, extract_regulation_links
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import CatalogField

StructureRelation = Literal["HAS_VERSION", "HAS_SECTION", "OWNED_BY", "FROM_SYSTEM", "REFERENCES"]
_MAX_TITLE: Final = 200


class StructureEdge(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_label: str
    source_key: str
    relation: StructureRelation
    target_label: str
    target_key: str
    basis: str  # where the fact comes from


class CorpusGraph(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    links: tuple[GraphLink, ...]  # lineage and regulation references, verified
    edges: tuple[StructureEdge, ...]
    unresolved: int  # candidate references that stayed unresolved


def _references(
    key: str, doc_id: str, document: ParsedDocument, pattern: re.Pattern[str]
) -> list[str]:
    """Document IDs written in this version's quotable text, other than its own."""
    named: set[str] = set()
    for block in document.blocks:
        if block.citation_eligibility in QUOTABLE:
            text = document.canonical_text[block.char_start : block.char_end]
            named.update(pattern.findall(text))
    return sorted(named - {doc_id})


def build_corpus_graph(catalog: VersionCatalog, regulations: RegulationIndex) -> CorpusGraph:
    versions = sorted((v for v in catalog.versions()), key=lambda v: v.key)
    with_text = [v for v in versions if v.text_id is not None]
    known_versions = frozenset(v.key for v in with_text)
    documents = frozenset(v.record.doc_id for v in versions)
    # longest first, so an ID is never matched as the prefix of a longer one
    alternatives = "|".join(re.escape(d) for d in sorted(documents, key=lambda d: (-len(d), d)))
    pattern = re.compile(rf"(?<![A-Za-z0-9-])(?:{alternatives})(?![A-Za-z0-9]|-[A-Za-z0-9])")

    links: list[GraphLink] = []
    edges: list[StructureEdge] = []
    unresolved = 0

    def edge(
        source_label: str,
        source_key: str,
        relation: StructureRelation,
        target_label: str,
        target_key: str,
        basis: str,
    ) -> None:
        edges.append(
            StructureEdge(
                source_label=source_label,
                source_key=source_key,
                relation=relation,
                target_label=target_label,
                target_key=target_key,
                basis=basis,
            )
        )

    for version in versions:
        record = version.record
        edge("PPDocument", record.doc_id, "HAS_VERSION", "PPVersion", version.key, "catalog")
        for item in record.fields:
            if item.selected_value is None:
                continue
            basis = f"catalog {item.field.value} ({item.confirmation.value})"
            if item.field is CatalogField.OWNER:
                edge("PPVersion", version.key, "OWNED_BY", "PPOwner", item.selected_value, basis)
            elif item.field is CatalogField.SOURCE_SYSTEM:
                edge(
                    "PPVersion", version.key, "FROM_SYSTEM", "PPSystem", item.selected_value, basis
                )

    for version in with_text:
        document = catalog.document(version.key)
        lineage = extract_lineage(version.key, document, known_versions, documents)
        regulation = extract_regulation_links(version.key, document, regulations)
        for link in (*lineage.links, *regulation.links):
            verify_link(link, document)
            links.append(link)
        unresolved += len(lineage.unresolved) + len(regulation.unresolved)
        for block in document.blocks:
            if block.kind is BlockKind.HEADING and block.citation_eligibility in QUOTABLE:
                title = " ".join(
                    document.canonical_text[block.char_start : block.char_end].split()
                )[:_MAX_TITLE]
                if title:
                    edge(
                        "PPVersion",
                        version.key,
                        "HAS_SECTION",
                        "PPSection",
                        f"{version.key}#{title}",
                        "heading",
                    )
        for target in _references(version.key, version.record.doc_id, document, pattern):
            edge("PPVersion", version.key, "REFERENCES", "PPDocument", target, "stated document ID")

    unique = {(e.source_key, e.relation, e.target_key): e for e in edges}
    return CorpusGraph(
        links=tuple(links),
        edges=tuple(unique[key] for key in sorted(unique)),
        unresolved=unresolved,
    )
