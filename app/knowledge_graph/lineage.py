"""Explicit lineage links from a version's own ``Replaces``/``Supersedes`` metadata row.

Code only, no LLM: a link is built only when a "Document Control"-style table row names one
explicit target, and that target is checked against the catalog before it becomes a link (never
guessed from version numbers or dates; never silently downgraded from a named version to its bare
document when that version is missing — user requirement 4). Prose mentions ("does not replace...")
are not metadata rows and are never linked.
"""

import hashlib
import re
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.ingestion.models import BlockKind, ParsedDocument, TextBlock
from app.knowledge_graph.models import (
    QUOTABLE,
    GraphLink,
    Relation,
    TargetKind,
    UnresolvedLink,
    UnresolvedReason,
    make_claim_id,
)
from app.storage.catalog_models import DOC_ID

_LABELS: Final = {"replaces": Relation.REPLACES, "supersedes": Relation.SUPERSEDES}
_NO_PREDECESSOR_VALUES: Final = frozenset({"new", "new document", "none"})
_SOURCE_KEY: Final = re.compile(r"^(?P<doc_id>.+)@v(?P<version>\d+)$")
_VERSION_SHORTHAND: Final = re.compile(r"^v\d+(?:\.0+)?$", re.IGNORECASE)
_WITH_DOC_AND_VERSION: Final = re.compile(
    r"^(?P<doc>[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\s+[Vv](?P<version>\d+)(?:\.0+)?\s*"
    r"(?:\(\s*\d{4}-\d{2}-\d{2}\s*\)|,?\s*(?:effective|dated)\s+\d{4}-\d{2}-\d{2})?$"
)
_VERSION_ONLY: Final = re.compile(
    r"^[Vv]ersion\s+(?P<version>\d+)(?:\.0+)?\s*,?\s*(?:effective|dated)\s+\d{4}-\d{2}-\d{2}$"
)


class LineageResult(BaseModel):
    """Everything found for one version: resolved links, unresolved candidates, and a count of
    explicit "no predecessor" statements (``New``/``None``), which are evidence, not omissions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    links: tuple[GraphLink, ...] = ()
    unresolved: tuple[UnresolvedLink, ...] = ()
    no_predecessor: int = 0


def _source_parts(source_key: str) -> tuple[str, int]:
    match = _SOURCE_KEY.match(source_key)
    if match is None:
        raise ValueError(f"not a version key: {source_key!r}")
    return match["doc_id"], int(match["version"])


def _parse_target(value: str, source_doc_id: str) -> tuple[TargetKind, str, int | None] | None:
    """What ``value`` names, or ``None`` if it is not one explicit document or version."""
    match = _WITH_DOC_AND_VERSION.match(value)
    if match is not None:
        return TargetKind.VERSION, match["doc"], int(match["version"])
    match = _VERSION_ONLY.match(value)
    if match is not None:
        return TargetKind.VERSION, source_doc_id, int(match["version"])
    if DOC_ID.fullmatch(value) and not _VERSION_SHORTHAND.match(value):
        return TargetKind.DOCUMENT, value, None
    return None


def _metadata_rows(document: ParsedDocument) -> list[TextBlock]:
    return [
        block
        for block in document.blocks
        if block.kind is BlockKind.TABLE_ROW and not block.is_header_row and len(block.cells) == 2
    ]


def extract_lineage(
    source_key: str,
    document: ParsedDocument,
    known_versions: frozenset[str],
    known_documents: frozenset[str],
) -> LineageResult:
    """Lineage links named by ``source_key``'s own canonical text, checked against the catalog.

    ``known_versions`` and ``known_documents`` are the catalog's resolved identities (never the
    text being read): a target that is not one of them is reported unresolved, not linked.
    """
    source_doc_id, source_version = _source_parts(source_key)
    links: list[GraphLink] = []
    unresolved: list[UnresolvedLink] = []
    no_predecessor = 0

    for block in _metadata_rows(document):
        label = block.cells[0].text.strip().lower()
        relation = _LABELS.get(label)
        if relation is None:
            continue
        value = block.cells[1].text.strip()
        quote, start, end = block.text, block.char_start, block.char_end

        if block.citation_eligibility not in QUOTABLE:
            unresolved.append(
                UnresolvedLink(
                    source_key=source_key,
                    reason=UnresolvedReason.NOT_QUOTABLE,
                    requested_target=None,
                    quote=quote,
                    start=start,
                    end=end,
                )
            )
            continue

        if value.lower() in _NO_PREDECESSOR_VALUES:
            no_predecessor += 1
            continue

        parsed = _parse_target(value, source_doc_id)
        if parsed is None:
            unresolved.append(
                UnresolvedLink(
                    source_key=source_key,
                    reason=UnresolvedReason.UNPARSED_VALUE,
                    requested_target=None,
                    quote=quote,
                    start=start,
                    end=end,
                )
            )
            continue

        kind, target_doc_id, target_version = parsed
        target_key = (
            f"{target_doc_id}@v{target_version}" if kind is TargetKind.VERSION else target_doc_id
        )
        is_self = (
            (target_doc_id, target_version) == (source_doc_id, source_version)
            if kind is TargetKind.VERSION
            else target_doc_id == source_doc_id
        )
        if is_self:
            unresolved.append(
                UnresolvedLink(
                    source_key=source_key,
                    reason=UnresolvedReason.SELF_REFERENCE,
                    requested_target=target_key,
                    quote=quote,
                    start=start,
                    end=end,
                )
            )
            continue

        if kind is TargetKind.VERSION and target_key not in known_versions:
            unresolved.append(
                UnresolvedLink(
                    source_key=source_key,
                    reason=UnresolvedReason.TARGET_VERSION_NOT_IN_CATALOG,
                    requested_target=target_key,
                    quote=quote,
                    start=start,
                    end=end,
                )
            )
            continue
        if kind is TargetKind.DOCUMENT and target_doc_id not in known_documents:
            unresolved.append(
                UnresolvedLink(
                    source_key=source_key,
                    reason=UnresolvedReason.TARGET_DOCUMENT_NOT_IN_CATALOG,
                    requested_target=target_doc_id,
                    quote=quote,
                    start=start,
                    end=end,
                )
            )
            continue

        canonical_sha256 = hashlib.sha256(document.canonical_text.encode("utf-8")).hexdigest()
        links.append(
            GraphLink(
                source_key=source_key,
                relation=relation,
                target_kind=kind,
                target_key=target_key,
                target_doc_id=target_doc_id,
                target_version=target_version,
                quote=quote,
                start=start,
                end=end,
                canonical_sha256=canonical_sha256,
                claim_id=make_claim_id(source_key, relation, target_key, quote, start),
            )
        )

    return LineageResult(
        links=tuple(links), unresolved=tuple(unresolved), no_predecessor=no_predecessor
    )
