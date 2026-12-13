"""Writes PolicyPilot's own lineage/regulation graph into Neo4j, workspace-scoped (Task 18).

Separate from LightRAG's own entity/relationship graph: distinct node labels (``PPVersion``,
``PPDocument``, ``PPRegulationSection``, ``PPRegulationPart``) and edge types (``REPLACES``,
``SUPERSEDES``, ``CITES_REGULATION``). LightRAG's own Neo4j backend isolates a workspace by giving
every node one extra NODE LABEL named after the workspace (``lightrag/kg/neo4j_impl.py``); that
convention is not relied on here, because this graph is not LightRAG's. Every node and edge this
module writes also carries an explicit ``workspace`` property, and every read, delete or drop
filters on it, so one workspace's lineage can be read, replaced or dropped without ever touching
another's (user safeguard 2) — ``drop_workspace`` is the only bulk-delete in this module and it is
always scoped by that property, never an unrestricted ``MATCH (n) DETACH DELETE n`` (safeguard 8).

Writes are idempotent (``MERGE`` keyed on ``claim_id``, which is itself deterministic from the
link's own evidence — see ``app.knowledge_graph.models.make_claim_id``), so replaying the same
links twice changes nothing. The relationship type is interpolated from ``Relation``, a closed
three-member enum, never from external input, so this stays parameterized Cypher in spirit: no
value reachable from a document or a user ever becomes part of the query text.
"""

from collections.abc import Sequence
from typing import Any, Final

from app.knowledge_graph.models import GraphLink, Relation, TargetKind

_STRUCTURE_LABELS: Final = frozenset(
    {"PPDocument", "PPVersion", "PPSection", "PPOwner", "PPSystem"}
)

_NODE_LABEL: Final = {
    TargetKind.VERSION: "PPVersion",
    TargetKind.DOCUMENT: "PPDocument",
    TargetKind.REGULATION_SECTION: "PPRegulationSection",
    TargetKind.REGULATION_PART: "PPRegulationPart",
}


def _merge_query(relation: Relation, target_label: str) -> str:
    # `relation.value` and `target_label` both come only from closed, server-side enums/maps
    # (never from a document or a user), so this interpolation cannot inject anything external.
    return (
        "MERGE (source:PPVersion {key: $source_key, workspace: $workspace}) "
        f"MERGE (target:{target_label} {{key: $target_key, workspace: $workspace}}) "
        f"MERGE (source)-[edge:{relation.value} {{claim_id: $claim_id}}]->(target) "
        "SET edge.workspace = $workspace, edge.quote = $quote, edge.start = $start, "
        "edge.end = $end, edge.canonical_sha256 = $canonical_sha256"
    )


def write_links(driver: Any, database: str, workspace: str, links: Sequence[GraphLink]) -> None:
    """Idempotently write ``links`` into Neo4j, every node and edge scoped to ``workspace``."""
    with driver.session(database=database) as session:
        for link in links:
            label = _NODE_LABEL[link.target_kind]
            query = _merge_query(link.relation, label)
            session.run(
                query,
                source_key=link.source_key,
                target_key=link.target_key,
                workspace=workspace,
                claim_id=link.claim_id,
                quote=link.quote,
                start=link.start,
                end=link.end,
                canonical_sha256=link.canonical_sha256,
            )


def read_links_from(
    driver: Any, database: str, workspace: str, source_key: str
) -> list[dict[str, Any]]:
    """Every link stored for ``source_key`` in ``workspace`` (for verification, not for answers)."""
    query = (
        "MATCH (source:PPVersion {key: $source_key, workspace: $workspace})-[edge]->(target) "
        "WHERE edge.workspace = $workspace "
        "RETURN type(edge) AS relation, target.key AS target_key, labels(target) AS target_labels, "
        "edge.quote AS quote, edge.start AS start, edge.end AS end, "
        "edge.canonical_sha256 AS canonical_sha256, edge.claim_id AS claim_id"
    )
    with driver.session(database=database) as session:
        result = session.run(query, source_key=source_key, workspace=workspace)
        return [dict(record) for record in result]


def delete_version(driver: Any, database: str, workspace: str, version_key: str) -> int:
    """Remove ``version_key``'s own outgoing lineage edges and its node, within ``workspace`` only.

    Never touches a target node another version still points to, and never touches another
    workspace's data (both filtered explicitly, not by label alone).
    """
    query = (
        "MATCH (source:PPVersion {key: $version_key, workspace: $workspace}) "
        "OPTIONAL MATCH (source)-[edge]->() "
        "WITH source, collect(edge) AS edges "
        "FOREACH (e IN edges | DELETE e) "
        "WITH source, size(edges) AS removed "
        "DETACH DELETE source "
        "RETURN removed"
    )
    with driver.session(database=database) as session:
        record = session.run(query, version_key=version_key, workspace=workspace).single()
        return int(record["removed"]) if record is not None else 0


def drop_workspace(driver: Any, database: str, workspace: str) -> int:
    """Remove every PolicyPilot lineage node and edge scoped to ``workspace``, and no other.

    The only bulk delete in this module; it always filters on the ``workspace`` property, never
    on label alone, so it cannot reach another workspace's nodes even if labels were reused.
    """
    query = (
        "MATCH (n) WHERE n.workspace = $workspace "
        "AND any(label IN labels(n) WHERE label STARTS WITH 'PP') "
        "WITH n, size([(n)-[r]-() WHERE r.workspace = $workspace | r]) AS edge_count "
        "DETACH DELETE n "
        "RETURN coalesce(sum(edge_count), 0) AS removed_edges, count(n) AS removed_nodes"
    )
    with driver.session(database=database) as session:
        record = session.run(query, workspace=workspace).single()
        if record is None:
            return 0
        return int(record["removed_nodes"])


def write_edges(driver: Any, database: str, workspace: str, edges: Sequence[Any]) -> None:
    """Idempotently write code-built structure edges (``app.knowledge_graph.build``).

    Labels and relation names come from closed, server-side values; every other value is a
    query parameter.
    """
    with driver.session(database=database) as session:
        for edge in edges:
            if edge.source_label not in _STRUCTURE_LABELS or edge.target_label not in (
                _STRUCTURE_LABELS
            ):
                raise ValueError("unknown node label")
            session.run(
                f"MERGE (source:{edge.source_label} {{key: $source_key, workspace: $workspace}}) "
                f"MERGE (target:{edge.target_label} {{key: $target_key, workspace: $workspace}}) "
                f"MERGE (source)-[edge:{edge.relation}]->(target) "
                "SET edge.workspace = $workspace, edge.basis = $basis",
                source_key=edge.source_key,
                target_key=edge.target_key,
                workspace=workspace,
                basis=edge.basis,
            )


def linked_versions(
    driver: Any, database: str, workspace: str, documents: Sequence[str], *, limit: int
) -> tuple[str, ...]:
    """Versions within two hops of the named documents: their own versions, versions that name
    them, and what those replace or supersede. Nearest first. Candidates only: eligibility on the
    date is decided by the caller."""
    if not documents:
        return ()
    query = (
        "MATCH (seed:PPDocument {workspace: $workspace}) WHERE seed.key IN $documents "
        "MATCH path = (seed)-[:HAS_VERSION|REFERENCES|SUPERSEDES|REPLACES*1..2]-"
        "(v:PPVersion {workspace: $workspace}) "
        "RETURN v.key AS key, min(length(path)) AS hops ORDER BY hops, key LIMIT $limit"
    )
    with driver.session(database=database) as session:
        rows = session.run(query, documents=list(documents), workspace=workspace, limit=limit)
        return tuple(str(row["key"]) for row in rows)
