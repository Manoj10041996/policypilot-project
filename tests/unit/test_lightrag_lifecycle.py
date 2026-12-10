"""LightRAG KV/status persistence, restart recovery, deletion and graph provenance (Task 18).

Real LightRAG over JSON KV/status storage, ``NetworkXStorage`` for the graph and
``NanoVectorDBStorage`` for vectors (user decision: Pinecone stays Task 17's own concern, kept out
of these tests so the two tasks' claims stay separable). A stub tokenizer and a tiny marker-based
"extraction" LLM (``tests.unit.lightrag_fakes``) stand in for a provider; no network, no model
call. ``tests/integration/test_neo4j_graph_live.py`` repeats the database-guard and workspace-
isolation claims against the real Neo4j container.
"""

from pathlib import Path
from typing import Any

from lightrag.base import DocStatus
from lightrag.utils import make_relation_chunk_key

from app.knowledge_graph.provenance import entity_provenance, relation_provenance
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import build_rag

SHARED = "Shared policy text about disputes. ENT_Acme ENT_Ledger REL_Acme_Ledger."
ONLY_V1 = "Version-one only text. ENT_Acme ENT_SoloOne REL_Acme_SoloOne."
ONLY_V2 = "Version-two only text. ENT_Acme ENT_SoloTwo REL_Acme_SoloTwo."


async def statuses(rag: Any) -> dict[str, str]:
    docs = await rag.doc_status.get_docs_by_statuses(list(DocStatus))
    return {doc_id: str(getattr(row.status, "value", row.status)) for doc_id, row in docs.items()}


def test_restart_recovery_reads_back_identical_documents_chunks_and_graph(tmp_path: Path) -> None:
    async def scenario() -> None:
        first = build_rag(tmp_path, "t18")
        await first.initialize_storages()
        await first.ainsert_custom_chunks(ONLY_V1, [ONLY_V1], doc_id="POL-1@v1")
        await first.ainsert_custom_chunks(ONLY_V2, [ONLY_V2], doc_id="POL-1@v2")
        before_statuses = await statuses(first)
        before_chunk = await first.text_chunks.get_by_id(
            (await first.doc_status.get_by_id("POL-1@v1"))["chunks_list"][0]
        )
        before_node = await first.chunk_entity_relation_graph.get_node("Acme")
        await first.finalize_storages()

        second = build_rag(tmp_path, "t18")
        await second.initialize_storages()
        assert (
            await statuses(second)
            == before_statuses
            == {
                "POL-1@v1": "processed",
                "POL-1@v2": "processed",
            }
        )
        after_chunk = await second.text_chunks.get_by_id(
            (await second.doc_status.get_by_id("POL-1@v1"))["chunks_list"][0]
        )
        assert after_chunk == before_chunk
        assert await second.chunk_entity_relation_graph.get_node("Acme") == before_node
        await second.finalize_storages()

    run_async(scenario())


def test_a_document_left_processing_by_a_crash_is_resumed_identically_on_restart(
    tmp_path: Path,
) -> None:
    text = "Crash recovery text about disputes. ENT_Acme ENT_Ledger REL_Acme_Ledger. " * 2

    async def scenario() -> None:
        first = build_rag(tmp_path, "t18")
        await first.initialize_storages()
        await first.ainsert(text, ids=["POL-X@v1"], file_paths=["x.txt"])
        assert await statuses(first) == {"POL-X@v1": "processed"}
        row = await first.doc_status.get_by_id("POL-X@v1")
        chunk_id = row["chunks_list"][0]
        # What a process crash leaves behind: the status record says PROCESSING (the write that
        # would have marked it PROCESSED never happened); nothing here simulates the crash itself.
        await first.doc_status.upsert({"POL-X@v1": {**row, "status": DocStatus.PROCESSING}})
        await first.doc_status.index_done_callback()
        await first.finalize_storages()

        second = build_rag(tmp_path, "t18")
        await second.initialize_storages()
        assert await statuses(second) == {"POL-X@v1": "processing"}
        await second.apipeline_process_enqueue_documents()
        assert await statuses(second) == {"POL-X@v1": "processed"}
        resumed_row = await second.doc_status.get_by_id("POL-X@v1")
        assert resumed_row["chunks_list"] == [chunk_id]  # the re-flush is idempotent
        assert await second.chunk_entity_relation_graph.get_node("Acme") is not None
        await second.finalize_storages()

    run_async(scenario())


def test_identical_text_in_two_versions_gets_distinct_chunk_and_full_doc_identity(
    tmp_path: Path,
) -> None:
    """Safeguard 3: two document versions with byte-identical text must not collide."""

    async def scenario() -> None:
        rag = build_rag(tmp_path, "t18")
        await rag.initialize_storages()
        await rag.ainsert_custom_chunks(SHARED, [SHARED], doc_id="POL-1@v1")
        await rag.ainsert_custom_chunks(SHARED, [SHARED], doc_id="POL-1@v2")

        assert await statuses(rag) == {"POL-1@v1": "processed", "POL-1@v2": "processed"}
        row1 = await rag.doc_status.get_by_id("POL-1@v1")
        row2 = await rag.doc_status.get_by_id("POL-1@v2")
        chunk1, chunk2 = row1["chunks_list"][0], row2["chunks_list"][0]
        assert chunk1 != chunk2, "identical text in two versions must not share one chunk id"
        assert (await rag.full_docs.get_by_id("POL-1@v1"))["content"] == SHARED
        assert (await rag.full_docs.get_by_id("POL-1@v2"))["content"] == SHARED

        prov = await entity_provenance(rag, "Acme")
        assert prov.version_keys == frozenset({"POL-1@v1", "POL-1@v2"})
        assert prov.truncated is False
        await rag.finalize_storages()

    run_async(scenario())


def test_plain_ainsert_deduplicates_identical_content_across_different_version_ids(
    tmp_path: Path,
) -> None:
    """Known limitation: ``ainsert`` deduplicates by content hash across an entire batch, even
    when the caller gives distinct explicit ids for the two versions. Ingestion of
    document-version identities must use ``ainsert_custom_chunks`` (per-document chunk
    scoping, see the test above), never plain ``ainsert``, when two versions might share text.
    """

    async def scenario() -> None:
        rag = build_rag(tmp_path, "t18")
        await rag.initialize_storages()
        await rag.ainsert(SHARED, ids=["POL-2@v1"], file_paths=["a.txt"])
        await rag.ainsert(SHARED, ids=["POL-2@v2"], file_paths=["b.txt"])

        assert await rag.doc_status.get_by_id("POL-2@v1") is not None
        assert await rag.doc_status.get_by_id("POL-2@v2") is None  # never created: deduplicated
        remaining = await statuses(rag)
        assert remaining.get("POL-2@v1") == "processed"
        assert "POL-2@v2" not in remaining
        await rag.finalize_storages()

    run_async(scenario())


def test_deleting_one_version_preserves_the_surviving_versions_evidence(tmp_path: Path) -> None:
    """Safeguard 6: deleting one version must not disturb entities, relationships, extraction
    records or vectors that a surviving version still needs."""

    async def scenario() -> None:
        rag = build_rag(tmp_path, "t18")
        await rag.initialize_storages()
        await rag.ainsert_custom_chunks(ONLY_V1, [ONLY_V1], doc_id="POL-1@v1")
        await rag.ainsert_custom_chunks(ONLY_V2, [ONLY_V2], doc_id="POL-1@v2")
        v2_chunk = (await rag.doc_status.get_by_id("POL-1@v2"))["chunks_list"][0]
        v2_cache_keys = (await rag.text_chunks.get_by_id(v2_chunk))["llm_cache_list"]

        result = await rag.adelete_by_doc_id("POL-1@v1")
        assert result.status == "success"

        assert await rag.doc_status.get_by_id("POL-1@v1") is None  # status row removed too
        assert await rag.doc_status.get_by_id("POL-1@v2") is not None
        assert await rag.full_docs.get_by_id("POL-1@v1") is None
        assert await rag.full_docs.get_by_id("POL-1@v2") is not None
        assert await rag.chunk_entity_relation_graph.get_node("SoloOne") is None  # v1-only: gone
        assert await rag.chunk_entity_relation_graph.get_node("SoloTwo") is not None  # kept

        prov = await entity_provenance(rag, "Acme")  # shared entity: narrows, never disappears
        assert prov.version_keys == frozenset({"POL-1@v2"})
        assert prov.truncated is False
        rel_prov = await relation_provenance(rag, "Acme", "SoloTwo")
        assert rel_prov.version_keys == frozenset({"POL-1@v2"})

        # the surviving chunk's own record and cache references are untouched
        assert (await rag.text_chunks.get_by_id(v2_chunk))["llm_cache_list"] == v2_cache_keys
        for key in v2_cache_keys:
            assert await rag.llm_response_cache.get_by_id(key) is not None
        await rag.finalize_storages()

    run_async(scenario())


def test_deleting_one_version_preserves_a_shared_relationships_provenance(
    tmp_path: Path,
) -> None:
    """Safeguards 3 and 6, specifically for a RELATIONSHIP two versions both support (not just a
    shared entity): the edge itself must survive deleting one version, and its provenance must
    narrow to the surviving version only -- never disappear, never still name the deleted one."""
    v1 = "Version-one shared relation text. ENT_Acme ENT_Ledger REL_Acme_Ledger ENT_SoloOne."
    v2 = "Version-two shared relation text. ENT_Acme ENT_Ledger REL_Acme_Ledger ENT_SoloTwo."

    async def scenario() -> None:
        rag = build_rag(tmp_path, "t18")
        await rag.initialize_storages()
        await rag.ainsert_custom_chunks(v1, [v1], doc_id="POL-6@v1")
        await rag.ainsert_custom_chunks(v2, [v2], doc_id="POL-6@v2")

        before = await relation_provenance(rag, "Acme", "Ledger")
        assert before.version_keys == frozenset({"POL-6@v1", "POL-6@v2"})

        result = await rag.adelete_by_doc_id("POL-6@v1")
        assert result.status == "success"
        assert await rag.doc_status.get_by_id("POL-6@v1") is None

        assert await rag.chunk_entity_relation_graph.get_edge("Acme", "Ledger") is not None
        after = await relation_provenance(rag, "Acme", "Ledger")
        assert after.version_keys == frozenset({"POL-6@v2"})  # narrowed, never vanished
        assert "POL-6@v1" not in after.version_keys
        await rag.finalize_storages()

    run_async(scenario())


def test_deleting_with_llm_cache_true_can_evict_a_cache_entry_a_survivor_still_lists(
    tmp_path: Path,
) -> None:
    """A narrow, documented limitation: when two versions share byte-identical chunk text, the
    LLM-response cache key is derived from the extraction PROMPT (the chunk's content), not from
    the chunk id, so both versions' ``text_chunks`` rows name the SAME cache entry. Deleting one
    of them with ``delete_llm_cache=True`` (never the default) removes that shared entry even
    though the surviving version's own row still lists it. The surviving version's stored
    entities, relationships, graph edges and vectors are unaffected either way (asserted here);
    only a cache entry that would help a future re-extraction is lost early. Production code must
    keep the default ``delete_llm_cache=False`` unless it first confirms no surviving version
    shares the deleted version's exact chunk text.
    """

    async def scenario() -> None:
        rag = build_rag(tmp_path, "t18")
        await rag.initialize_storages()
        await rag.ainsert_custom_chunks(SHARED, [SHARED], doc_id="POL-3@v1")
        await rag.ainsert_custom_chunks(SHARED, [SHARED], doc_id="POL-3@v2")
        v1_chunk = (await rag.doc_status.get_by_id("POL-3@v1"))["chunks_list"][0]
        v2_chunk = (await rag.doc_status.get_by_id("POL-3@v2"))["chunks_list"][0]
        v1_keys = (await rag.text_chunks.get_by_id(v1_chunk))["llm_cache_list"]
        v2_keys = (await rag.text_chunks.get_by_id(v2_chunk))["llm_cache_list"]
        assert v1_keys == v2_keys and v1_keys, "identical text shares one extraction cache key"

        await rag.adelete_by_doc_id("POL-3@v1", delete_llm_cache=True)

        for key in v2_keys:
            assert await rag.llm_response_cache.get_by_id(key) is None  # the documented limit
        # the surviving version's own stored evidence is still intact and correct
        assert await rag.full_docs.get_by_id("POL-3@v2") is not None
        assert await rag.chunk_entity_relation_graph.get_node("Acme") is not None
        prov = await entity_provenance(rag, "Acme")
        assert prov.version_keys == frozenset({"POL-3@v2"})
        await rag.finalize_storages()

    run_async(scenario())


def test_entity_provenance_uses_the_full_tracking_row_not_the_graph_nodes_truncated_view(
    tmp_path: Path,
) -> None:
    """Safeguard 7: provenance must read the dedicated chunk-tracking row (never truncated for
    this test's small source-id limit), and must say so when it has to fall back to the graph."""

    async def scenario() -> None:
        rag = build_rag(tmp_path, "t18", max_source_ids_per_entity=1)
        await rag.initialize_storages()
        await rag.ainsert_custom_chunks(ONLY_V1, [ONLY_V1], doc_id="POL-4@v1")
        await rag.ainsert_custom_chunks(SHARED, [SHARED], doc_id="POL-4@v2")  # also names Acme

        node = await rag.chunk_entity_relation_graph.get_node("Acme")
        tracked = await rag.entity_chunks.get_by_id("Acme")
        assert len(tracked["chunk_ids"]) == 2  # the full row keeps both
        assert len(node["source_id"].split("<SEP>")) == 1  # the graph's own view is truncated

        prov = await entity_provenance(rag, "Acme")
        assert prov.version_keys == frozenset({"POL-4@v1", "POL-4@v2"})  # from the full row
        assert prov.truncated is False

        # with no tracking row at all, provenance still answers, but flags the fallback
        await rag.entity_chunks.delete(["Acme"])
        fallback = await entity_provenance(rag, "Acme")
        assert fallback.truncated is True
        assert fallback.version_keys  # the graph's own (possibly limited) view, not silence
        await rag.finalize_storages()

    run_async(scenario())


def test_relation_provenance_resolves_the_relation_chunk_key_regardless_of_edge_direction(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        rag = build_rag(tmp_path, "t18")
        await rag.initialize_storages()
        await rag.ainsert_custom_chunks(SHARED, [SHARED], doc_id="POL-5@v1")

        key = make_relation_chunk_key("Acme", "Ledger")
        assert await rag.relation_chunks.get_by_id(key) is not None
        forward = await relation_provenance(rag, "Acme", "Ledger")
        backward = await relation_provenance(rag, "Ledger", "Acme")
        assert forward.version_keys == backward.version_keys == frozenset({"POL-5@v1"})

        missing = await relation_provenance(rag, "Acme", "NoSuchEntity")
        assert missing.version_keys == frozenset()
        assert missing.truncated is False
        await rag.finalize_storages()

    run_async(scenario())
