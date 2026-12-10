"""Live Neo4j checks for the graph/KV integration (Task 18).

Needs ``docker compose up -d neo4j`` and ``NEO4J_PASSWORD`` in ``.env`` (same requirement as
``test_neo4j_live.py``, Task 15). Run with
``uv run pytest tests/integration/test_neo4j_graph_live.py -m live``. Every write here uses its
own randomly generated test workspace
(``t18<8 hex characters>``); cleanup is verified at the end of every test and is always scoped to
that workspace and its own LightRAG-created index, never an unrestricted delete (user safeguard 8).
"""

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from neo4j import GraphDatabase

from app.core.config import Settings, load_settings
from app.knowledge_graph.lineage_store import (
    delete_version,
    drop_workspace,
    read_links_from,
    write_links,
)
from app.knowledge_graph.models import GraphLink, Relation, TargetKind, make_claim_id
from app.knowledge_graph.provenance import entity_provenance
from app.storage.lightrag_stores import (
    GraphDatabaseError,
    assert_graph_bound,
    prepare_neo4j_environment,
    verify_graph_database,
)
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import build_rag

pytestmark = pytest.mark.live
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def settings() -> Settings:
    loaded = load_settings(ROOT / ".env")
    if loaded.neo4j_password is None:
        pytest.skip("NEO4J_PASSWORD is not configured")
    return loaded


@pytest.fixture
def driver(settings: Settings) -> Iterator[Any]:
    assert settings.neo4j_password is not None
    opened = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password.get_secret_value()),
        connection_timeout=10,
    )
    yield opened
    opened.close()


def test_the_configured_database_is_verified_without_creating_or_falling_back(
    settings: Settings,
) -> None:
    verify_graph_database(settings)  # must not raise: the configured database really exists


def test_a_nonexistent_database_fails_clearly_and_is_never_created(
    settings: Settings, driver: Any
) -> None:
    missing = f"t18missing{uuid.uuid4().hex[:8]}"
    bad = Settings(
        _env_file=None,
        NEO4J_URI=settings.neo4j_uri,
        NEO4J_USERNAME=settings.neo4j_username,
        NEO4J_PASSWORD=settings.neo4j_password.get_secret_value(),  # type: ignore[union-attr]
        NEO4J_DATABASE=missing,
    )

    with pytest.raises(GraphDatabaseError, match="does not exist"):
        verify_graph_database(bad)

    # the check must never have created it (Community Edition's own CREATE DATABASE fallback,
    # which this guard exists to avoid, would otherwise make this database appear here)
    names = driver.execute_query("SHOW DATABASES YIELD name RETURN name").records
    assert missing not in {record["name"] for record in names}


def test_assert_graph_bound_catches_a_fallback_after_the_fact(settings: Settings) -> None:
    class BoundToDefault:
        _DATABASE = None  # what a Community Edition fallback leaves behind

    with pytest.raises(GraphDatabaseError, match="fell back"):
        assert_graph_bound(BoundToDefault(), settings)


def test_lineage_workspaces_are_isolated_by_property_not_by_key_text(
    settings: Settings, driver: Any
) -> None:
    """Safeguard 2: two workspaces using the IDENTICAL source/target key strings must not see,
    nor affect, each other's data; deleting one workspace must leave the other intact."""
    ws_a, ws_b = f"t18{uuid.uuid4().hex[:8]}", f"t18{uuid.uuid4().hex[:8]}"
    database = settings.neo4j_database
    shared_source, shared_target = "DOC-SHARED@v2", "DOC-SHARED@v1"

    def one_link() -> GraphLink:
        quote = "Supersedes | DOC-SHARED v1"
        return GraphLink(
            source_key=shared_source,
            relation=Relation.SUPERSEDES,
            target_kind=TargetKind.VERSION,
            target_key=shared_target,
            target_doc_id="DOC-SHARED",
            target_version=1,
            quote=quote,
            start=0,
            end=len(quote),
            canonical_sha256="0" * 64,
            claim_id=make_claim_id(shared_source, Relation.SUPERSEDES, shared_target, quote, 0),
        )

    try:
        write_links(driver, database, ws_a, [one_link()])
        write_links(driver, database, ws_b, [one_link()])

        assert len(read_links_from(driver, database, ws_a, shared_source)) == 1
        assert len(read_links_from(driver, database, ws_b, shared_source)) == 1

        removed_in_a = delete_version(driver, database, ws_a, shared_source)
        assert removed_in_a == 1
        assert read_links_from(driver, database, ws_a, shared_source) == []
        # ws_b's identically-keyed node and edge must be completely unaffected
        assert len(read_links_from(driver, database, ws_b, shared_source)) == 1
    finally:
        removed_a = drop_workspace(driver, database, ws_a)
        removed_b = drop_workspace(driver, database, ws_b)

    assert removed_b >= 1  # ws_b still had its node (the earlier delete only touched ws_a)
    # cleanup verification: both test workspaces are now empty, and only these two were touched
    assert read_links_from(driver, database, ws_a, shared_source) == []
    assert read_links_from(driver, database, ws_b, shared_source) == []
    remaining = driver.execute_query(
        "MATCH (n) WHERE n.workspace IN [$a, $b] RETURN count(n) AS n", a=ws_a, b=ws_b
    ).records
    assert remaining[0]["n"] == 0
    assert removed_a == 1


def test_drop_workspace_never_touches_another_workspaces_pp_nodes(
    settings: Settings, driver: Any
) -> None:
    ws_mine, ws_other = f"t18{uuid.uuid4().hex[:8]}", f"t18{uuid.uuid4().hex[:8]}"
    database = settings.neo4j_database
    try:
        link_mine = GraphLink(
            source_key="A@v1",
            relation=Relation.REPLACES,
            target_kind=TargetKind.DOCUMENT,
            target_key="B",
            target_doc_id="B",
            quote="Replaces | B",
            start=0,
            end=12,
            canonical_sha256="0" * 64,
            claim_id=make_claim_id("A@v1", Relation.REPLACES, "B", "Replaces | B", 0),
        )
        link_other = link_mine.model_copy(
            update={
                "claim_id": make_claim_id("A@v1", Relation.REPLACES, "B", "Replaces | B", 1),
            }
        )
        write_links(driver, database, ws_mine, [link_mine])
        write_links(driver, database, ws_other, [link_other])

        removed = drop_workspace(driver, database, ws_mine)
        assert removed >= 1
        assert read_links_from(driver, database, ws_mine, "A@v1") == []
        assert len(read_links_from(driver, database, ws_other, "A@v1")) == 1
    finally:
        drop_workspace(driver, database, ws_mine)
        drop_workspace(driver, database, ws_other)

    remaining = driver.execute_query(
        "MATCH (n) WHERE n.workspace IN [$a, $b] RETURN count(n) AS n",
        a=ws_mine,
        b=ws_other,
    ).records
    assert remaining[0]["n"] == 0


def test_native_neo4j_lightrag_graph_restart_recovery_deletion_and_provenance(
    settings: Settings, driver: Any, tmp_path: Path
) -> None:
    """The offline claims of ``test_lightrag_lifecycle.py`` (restart recovery, deletion
    isolation, provenance), repeated here against the real Neo4j container with
    ``graph_storage="Neo4JStorage"`` instead of ``NetworkXStorage``. Cleanup uses the graph
    storage's own ``drop()``, which deletes only nodes carrying this test's workspace label --
    plus an explicit drop of the indexes LightRAG creates for that label on ``initialize()`` (one
    range index on ``entity_id``, one full-text index), which ``drop()`` itself does not remove
    (verified empirically: both were left behind by earlier runs of this very test, found by
    querying ``SHOW INDEXES`` for the label rather than by guessing names). The whole scenario
    runs under one OUTER ``try``/``finally`` keyed only on the test's own randomly generated
    label, so cleanup runs even if an assertion fails before the "restart" instance (``second``)
    is ever built -- it does not depend on any particular ``rag`` instance surviving to clean up
    after itself."""
    workspace = f"t18lr{uuid.uuid4().hex[:8]}"
    prepare_neo4j_environment(settings)
    only_v1 = "Version-one only text. ENT_Acme ENT_SoloOne REL_Acme_SoloOne."
    only_v2 = "Version-two only text. ENT_Acme ENT_SoloTwo REL_Acme_SoloTwo."

    async def scenario() -> None:
        first = build_rag(tmp_path, workspace, graph_storage="Neo4JStorage")
        verify_graph_database(settings)
        await first.initialize_storages()
        try:
            assert_graph_bound(first.chunk_entity_relation_graph, settings)
            await first.ainsert_custom_chunks(only_v1, [only_v1], doc_id="POL-1@v1")
            await first.ainsert_custom_chunks(only_v2, [only_v2], doc_id="POL-1@v2")
            node_before = await first.chunk_entity_relation_graph.get_node("Acme")
        finally:
            await first.finalize_storages()

        # "restart": a fresh LightRAG instance, over the same working_dir/workspace/database
        second = build_rag(tmp_path, workspace, graph_storage="Neo4JStorage")
        await second.initialize_storages()
        try:
            assert_graph_bound(second.chunk_entity_relation_graph, settings)
            assert await second.chunk_entity_relation_graph.get_node("Acme") == node_before

            prov = await entity_provenance(second, "Acme")
            assert prov.version_keys == frozenset({"POL-1@v1", "POL-1@v2"})

            result = await second.adelete_by_doc_id("POL-1@v1")
            assert result.status == "success"
            assert await second.chunk_entity_relation_graph.get_node("SoloOne") is None
            assert await second.chunk_entity_relation_graph.get_node("SoloTwo") is not None
            narrowed = await entity_provenance(second, "Acme")
            assert narrowed.version_keys == frozenset({"POL-1@v2"})
        finally:
            await second.finalize_storages()

    try:
        run_async(scenario())
    finally:
        # unconditional, label-scoped cleanup: runs whether the failure (if any) was inside
        # `first`'s block, `second`'s block, or nowhere at all, and never depends on either
        # LightRAG instance still being around to call its own `drop()`
        driver.execute_query(f"MATCH (n:`{workspace}`) DETACH DELETE n")
        leftover = driver.execute_query(
            "SHOW INDEXES YIELD name, labelsOrTypes WHERE labelsOrTypes = [$label] RETURN name",
            label=workspace,
        ).records
        for row in leftover:
            driver.execute_query(f"DROP INDEX {row['name']} IF EXISTS")

    label_count = driver.execute_query(f"MATCH (n:`{workspace}`) RETURN count(n) AS n").records
    assert label_count[0]["n"] == 0  # cleanup verified: this test's own label is now empty
    remaining_indexes = driver.execute_query(
        "SHOW INDEXES YIELD name, labelsOrTypes WHERE labelsOrTypes = [$label] RETURN name",
        label=workspace,
    ).records
    assert remaining_indexes == []  # every index this test's label created is also gone


def test_pp_lineage_nodes_never_appear_in_lightrags_own_graph_queries(
    settings: Settings, driver: Any, tmp_path: Path
) -> None:
    """User safeguard 2 / point 4: even when a PP* lineage node's ``key`` is the exact same
    string as a LightRAG entity's ``entity_id`` (a deliberate collision, not just a coincidence
    the design happens to avoid), LightRAG's own label-scoped queries -- ``get_node``,
    ``node_degree``, ``edge_degree``, ``get_all_labels`` -- must return exactly what they would
    without the PP* data, because a PP* node never carries the LightRAG workspace label Neo4j
    matches on. Checked by comparison (before vs. after writing the colliding PP* data), not by
    argument. Everything touching ``rag`` runs inside one ``scenario()`` / one ``run_async()``
    call, as LightRAG's background workers are bound to that one event loop.

    ``prepare_neo4j_environment`` and ``assert_graph_bound`` are required here, not optional:
    an earlier version of this test omitted them and silently reproduced the module's own
    vulnerability -- LightRAG guessed a database named ``chunk-entity-relation`` (sanitized from
    its internal namespace), failed to find or create it, and fell back to the default database
    without raising, exactly the failure Task 18's guard exists to catch.
    """
    workspace = f"t18lr{uuid.uuid4().hex[:8]}"
    pp_workspace = f"t18pp{uuid.uuid4().hex[:8]}"
    database = settings.neo4j_database
    text = "Colliding-name text. ENT_Acme ENT_Ledger REL_Acme_Ledger."
    quote = "Replaces | Ledger"

    async def probe(graph: Any) -> dict[str, Any]:
        return {
            "node": await graph.get_node("Acme"),
            "degree": await graph.node_degree("Acme"),
            "edge_degree": await graph.edge_degree("Acme", "Ledger"),
            "labels": await graph.get_all_labels(),
        }

    async def scenario() -> tuple[dict[str, Any], dict[str, Any], int]:
        prepare_neo4j_environment(settings)
        rag = build_rag(tmp_path, workspace, graph_storage="Neo4JStorage")
        await rag.initialize_storages()
        try:
            assert_graph_bound(rag.chunk_entity_relation_graph, settings)
            await rag.ainsert_custom_chunks(text, [text], doc_id="POL-7@v1")
            graph = rag.chunk_entity_relation_graph
            before = await probe(graph)

            # a PP* node whose key is literally "Acme" (same string as the LightRAG entity_id),
            # written with the plain synchronous driver -- safe to call from inside this
            # coroutine, it never touches the event loop LightRAG's workers depend on
            link = GraphLink(
                source_key="Acme",
                relation=Relation.REPLACES,
                target_kind=TargetKind.DOCUMENT,
                target_key="Ledger",
                target_doc_id="Ledger",
                quote=quote,
                start=0,
                end=len(quote),
                canonical_sha256="0" * 64,
                claim_id=make_claim_id("Acme", Relation.REPLACES, "Ledger", quote, 0),
            )
            write_links(driver, database, pp_workspace, [link])
            # confirm the collision write actually landed (never a vacuous comparison)
            landed = len(read_links_from(driver, database, pp_workspace, "Acme"))

            after = await probe(graph)
        finally:
            drop_workspace(driver, database, pp_workspace)
            await rag.chunk_entity_relation_graph.drop()
            await rag.finalize_storages()
        return before, after, landed

    try:
        before, after, landed = run_async(scenario())
    finally:
        leftover = driver.execute_query(
            "SHOW INDEXES YIELD name, labelsOrTypes WHERE labelsOrTypes = [$label] RETURN name",
            label=workspace,
        ).records
        for row in leftover:
            driver.execute_query(f"DROP INDEX {row['name']} IF EXISTS")

    assert landed == 1
    assert after == before  # byte-for-byte: the PP* write changed nothing LightRAG sees

    remaining_pp = driver.execute_query(
        "MATCH (n) WHERE n.workspace = $ws RETURN count(n) AS n", ws=pp_workspace
    ).records
    assert remaining_pp[0]["n"] == 0
    remaining_lr = driver.execute_query(f"MATCH (n:`{workspace}`) RETURN count(n) AS n").records
    assert remaining_lr[0]["n"] == 0
