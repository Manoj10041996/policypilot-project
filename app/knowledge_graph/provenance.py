"""Version-level provenance for a LightRAG entity or relationship (Task 18).

Resolves an entity or relationship to the ``(doc_id, version)`` keys of the chunks that support
it, using only stored records: the dedicated chunk-tracking KV rows LightRAG maintains
(``entity_chunks``/``relation_chunks``), never the merged entity/relationship description text
(CLAUDE.md section 5: "never inject merged LightRAG entity/relation descriptions into answer-model
context"). A graph node's own ``source_id`` is truncated by ``max_source_ids_per_entity`` /
``max_source_ids_per_relation`` once an entity or relationship accumulates enough sources, so it is
used only as a last resort when no tracking row exists, and the result says so (user safeguard 7:
never claim complete provenance when LightRAG truncates source references).
"""

from dataclasses import dataclass
from typing import Any

from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.utils import has_chunk_tracking_row, make_relation_chunk_key


@dataclass(frozen=True)
class Provenance:
    """The version keys supporting one entity or relationship, and whether the view is complete."""

    name: str
    version_keys: frozenset[str]
    truncated: bool  # True: this is the graph's own (possibly limited) source_id, not the full row


async def _version_keys_for_chunks(rag: Any, chunk_ids: list[str]) -> frozenset[str]:
    if not chunk_ids:
        return frozenset()
    rows = await rag.text_chunks.get_by_ids(chunk_ids)
    return frozenset(
        row["full_doc_id"] for row in rows if row is not None and row.get("full_doc_id")
    )


async def entity_provenance(rag: Any, entity_name: str) -> Provenance:
    """Which document versions support entity ``entity_name``, from stored chunk tracking."""
    stored = await rag.entity_chunks.get_by_id(entity_name) if rag.entity_chunks else None
    if has_chunk_tracking_row(stored):
        assert isinstance(stored, dict)  # what has_chunk_tracking_row just checked
        chunk_ids = [chunk_id for chunk_id in stored.get("chunk_ids", []) if chunk_id]
        return Provenance(entity_name, await _version_keys_for_chunks(rag, chunk_ids), False)

    node = await rag.chunk_entity_relation_graph.get_node(entity_name)
    if node is None:
        return Provenance(entity_name, frozenset(), False)
    chunk_ids = [
        chunk_id for chunk_id in (node.get("source_id") or "").split(GRAPH_FIELD_SEP) if chunk_id
    ]
    return Provenance(entity_name, await _version_keys_for_chunks(rag, chunk_ids), True)


async def relation_provenance(rag: Any, source: str, target: str) -> Provenance:
    """Which document versions support the relationship between ``source`` and ``target``."""
    name = f"{source}~{target}"
    key = make_relation_chunk_key(source, target)
    stored = await rag.relation_chunks.get_by_id(key) if rag.relation_chunks else None
    if has_chunk_tracking_row(stored):
        assert isinstance(stored, dict)  # what has_chunk_tracking_row just checked
        chunk_ids = [chunk_id for chunk_id in stored.get("chunk_ids", []) if chunk_id]
        return Provenance(name, await _version_keys_for_chunks(rag, chunk_ids), False)

    edge = await rag.chunk_entity_relation_graph.get_edge(
        source, target
    ) or await rag.chunk_entity_relation_graph.get_edge(target, source)
    if edge is None:
        return Provenance(name, frozenset(), False)
    chunk_ids = [
        chunk_id for chunk_id in (edge.get("source_id") or "").split(GRAPH_FIELD_SEP) if chunk_id
    ]
    return Provenance(name, await _version_keys_for_chunks(rag, chunk_ids), True)
