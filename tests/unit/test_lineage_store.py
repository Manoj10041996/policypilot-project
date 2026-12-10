"""Cypher construction for the Neo4j lineage store (Task 18), offline: a fake driver/session.

A fake driver only records what ``lineage_store`` sends it; it does not simulate Cypher. The real
behaviour (idempotent writes, workspace isolation, cleanup) is proven against the actual Neo4j
container in ``tests/integration/test_neo4j_graph_live.py`` (``live``). This file's job is to
catch a regression that removes the workspace filter itself, or that lets an edge's relationship
type come from anything but the closed ``Relation`` enum.
"""

from typing import Any

import pytest

from app.knowledge_graph.lineage_store import (
    delete_version,
    drop_workspace,
    read_links_from,
    write_links,
)
from app.knowledge_graph.models import GraphLink, Relation, TargetKind, make_claim_id


def link(
    source: str, relation: Relation, kind: TargetKind, target: str, *, quote: str = "Quote"
) -> GraphLink:
    target_doc_id, target_version = None, None
    if kind is TargetKind.VERSION:
        doc_id, _, version = target.partition("@v")
        target_doc_id, target_version = doc_id, int(version)
    return GraphLink(
        source_key=source,
        relation=relation,
        target_kind=kind,
        target_key=target,
        target_doc_id=target_doc_id,
        target_version=target_version,
        quote=quote,
        start=0,
        end=len(quote),
        canonical_sha256="0" * 64,
        claim_id=make_claim_id(source, relation, target, quote, 0),
    )


class FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class FakeSession:
    def __init__(
        self, calls: list[tuple[str, dict[str, Any]]], result_rows: list[dict[str, Any]]
    ) -> None:
        self.calls = calls
        self.result_rows = result_rows

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def run(self, query: str, **params: Any) -> FakeResult:
        self.calls.append((query, params))
        return FakeResult(self.result_rows)


class FakeDriver:
    def __init__(self, result_rows: list[dict[str, Any]] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.databases_used: list[str] = []
        self.result_rows = result_rows or []

    def session(self, database: str) -> FakeSession:
        self.databases_used.append(database)
        return FakeSession(self.calls, self.result_rows)


@pytest.mark.parametrize(
    ("relation", "kind", "label", "target"),
    [
        (Relation.REPLACES, TargetKind.DOCUMENT, "PPDocument", "DOC-1"),
        (Relation.SUPERSEDES, TargetKind.VERSION, "PPVersion", "DOC-1@v1"),
        (
            Relation.CITES_REGULATION,
            TargetKind.REGULATION_SECTION,
            "PPRegulationSection",
            "reg-e:1005.11",
        ),
        (Relation.CITES_REGULATION, TargetKind.REGULATION_PART, "PPRegulationPart", "reg-e:1005"),
    ],
)
def test_write_links_uses_the_closed_relation_and_the_mapped_label(
    relation: Relation, kind: TargetKind, label: str, target: str
) -> None:
    driver = FakeDriver()
    one_link = link("POL-1@v1", relation, kind, target)
    write_links(driver, "neo4j", "ws-a", [one_link])

    assert driver.databases_used == ["neo4j"]
    (query, params) = driver.calls[0]
    assert f"[edge:{relation.value} " in query
    assert f"target:{label} " in query
    assert "workspace: $workspace" in query
    assert params == {
        "source_key": "POL-1@v1",
        "target_key": target,
        "workspace": "ws-a",
        "claim_id": one_link.claim_id,
        "quote": "Quote",
        "start": 0,
        "end": 5,
        "canonical_sha256": "0" * 64,
    }


def test_write_links_sends_one_call_per_link_and_only_relation_literals() -> None:
    driver = FakeDriver()
    links = [
        link("POL-1@v2", Relation.SUPERSEDES, TargetKind.VERSION, "POL-1@v1"),
        link("POL-1@v2", Relation.CITES_REGULATION, TargetKind.REGULATION_PART, "reg-e:1005"),
    ]
    write_links(driver, "neo4j", "ws-a", links)

    assert len(driver.calls) == 2
    sent_relations = {query.split("[edge:")[1].split(" ")[0] for query, _ in driver.calls}
    assert sent_relations == {Relation.SUPERSEDES.value, Relation.CITES_REGULATION.value}
    allowed = {member.value for member in Relation}
    assert sent_relations <= allowed  # nothing outside the closed enum ever reaches a query


def test_read_links_from_filters_by_both_source_and_workspace() -> None:
    driver = FakeDriver([{"relation": "SUPERSEDES", "target_key": "POL-1@v1"}])
    rows = read_links_from(driver, "neo4j", "ws-a", "POL-1@v2")

    assert rows == [{"relation": "SUPERSEDES", "target_key": "POL-1@v1"}]
    (query, params) = driver.calls[0]
    assert "key: $source_key, workspace: $workspace" in query
    assert "edge.workspace = $workspace" in query
    assert params == {"source_key": "POL-1@v2", "workspace": "ws-a"}


def test_delete_version_matches_only_its_own_version_node_in_its_own_workspace() -> None:
    driver = FakeDriver([{"removed": 3}])
    removed = delete_version(driver, "neo4j", "ws-a", "POL-1@v1")

    assert removed == 3
    (query, params) = driver.calls[0]
    assert "PPVersion {key: $version_key, workspace: $workspace}" in query
    assert params == {"version_key": "POL-1@v1", "workspace": "ws-a"}
    # never a bare label match or an unscoped delete
    assert "MATCH (n) DETACH DELETE n" not in query
    assert "workspace" in query


def test_drop_workspace_filters_on_the_workspace_property_not_label_alone() -> None:
    driver = FakeDriver([{"removed_edges": 2, "removed_nodes": 1}])
    removed = drop_workspace(driver, "neo4j", "ws-a")

    assert removed == 1
    (query, params) = driver.calls[0]
    assert "n.workspace = $workspace" in query
    assert "STARTS WITH 'PP'" in query
    assert params == {"workspace": "ws-a"}
    assert "MATCH (n) DETACH DELETE n" not in query  # never unrestricted


def test_drop_workspace_with_no_matches_removes_nothing() -> None:
    driver = FakeDriver([])  # .single() returns None: nothing matched
    assert drop_workspace(driver, "neo4j", "ws-empty") == 0


def test_delete_version_with_no_matching_node_removes_nothing() -> None:
    driver = FakeDriver([])
    assert delete_version(driver, "neo4j", "ws-a", "NO-SUCH@v1") == 0
