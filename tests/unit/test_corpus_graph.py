"""The code-built graph: only catalog facts and literal text become edges; writes are scoped."""

from pathlib import Path
from typing import Any

from app.knowledge_graph.build import build_corpus_graph
from app.knowledge_graph.lineage_store import linked_versions, write_edges
from app.knowledge_graph.regulation_links import RegulationIndex
from app.storage.catalog import VersionCatalog
from tests.unit import release_builders as build

SOP2 = f"{build.SOP}@v2"
INDEX = RegulationIndex(frozenset(), frozenset())


def graph(tmp_path: Path) -> Any:
    path = build.build_baseline(tmp_path)
    with VersionCatalog.open(path) as catalog:
        return build_corpus_graph(catalog, INDEX)


def edges_of(built: Any, relation: str) -> set[tuple[str, str]]:
    return {(e.source_key, e.target_key) for e in built.edges if e.relation == relation}


def test_each_version_belongs_to_its_document(tmp_path: Path) -> None:
    built = graph(tmp_path)
    assert (build.SOP, SOP2) in edges_of(built, "HAS_VERSION")
    assert all(
        target.startswith(source + "@v") for source, target in edges_of(built, "HAS_VERSION")
    )


def test_a_document_id_written_in_the_text_is_a_stated_reference(tmp_path: Path) -> None:
    built = graph(tmp_path)
    references = edges_of(built, "REFERENCES")
    # no version references its own document, and every target is a known document
    documents = {source for source, _ in edges_of(built, "HAS_VERSION")}
    assert all(
        target in documents and not key.startswith(f"{target}@") for key, target in references
    )


def test_building_twice_gives_the_same_graph(tmp_path: Path) -> None:
    first = graph(tmp_path / "a")
    second = graph(tmp_path / "b")
    assert first.edges == second.edges and first.links == second.links


class Session:
    def __init__(self, log: list[tuple[str, dict[str, Any]]], rows: list[dict[str, Any]]) -> None:
        self.log, self.rows = log, rows

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def run(self, query: str, **parameters: Any) -> list[dict[str, Any]]:
        self.log.append((query, parameters))
        return self.rows


class Driver:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.log: list[tuple[str, dict[str, Any]]] = []
        self.rows = rows or []

    def session(self, **_: Any) -> Session:
        return Session(self.log, self.rows)


def test_every_write_is_scoped_to_the_workspace_and_parameterized(tmp_path: Path) -> None:
    built = graph(tmp_path)
    driver = Driver()
    write_edges(driver, "neo4j", "corpuslocal", built.edges)
    assert len(driver.log) == len(built.edges)
    for query, parameters in driver.log:
        assert query.startswith("MERGE") and parameters["workspace"] == "corpuslocal"
        assert parameters["source_key"] not in query  # no value is ever part of the query text


def test_linked_versions_are_read_for_the_named_documents_only() -> None:
    driver = Driver([{"key": "POL-1@v1", "hops": 1}, {"key": "CPS-SOP-9@v2", "hops": 2}])
    found = linked_versions(driver, "neo4j", "corpuslocal", ["POL-1"], limit=5)
    assert found == ("POL-1@v1", "CPS-SOP-9@v2")
    query, parameters = driver.log[0]
    assert parameters == {"documents": ["POL-1"], "workspace": "corpuslocal", "limit": 5}
    assert "POL-1" not in query
    assert linked_versions(driver, "neo4j", "corpuslocal", [], limit=5) == ()
    assert len(driver.log) == 1  # nothing to ask about, so nothing is asked
