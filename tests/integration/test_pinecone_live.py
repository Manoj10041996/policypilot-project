"""Live smoke test of the Pinecone adapter on the permanent ``policypilot`` index (Task 17).

NOT APPROVED TO RUN until the user confirms the index is ready and approves the run. The model and
dimension below are PROVISIONAL (text-embedding-3-large at 1024, pending the separately approved
availability check and evaluation).

Setup (done by the user): index ``policypilot``, dense, 1024 dimensions, cosine, serverless AWS
us-east-1, deletion protection on, tagged ``policypilot_embedding_model=text-embedding-3-large`` and
``policypilot_embedding_dim=1024``; ``PINECONE_API_KEY`` and ``PINECONE_INDEX_NAME=policypilot`` in
``.env``. The run needs this shell gate (set for the run only, never in ``.env``):

    PINECONE_LIVE_SMOKE=task17 \\
        uv run pytest tests/integration/test_pinecone_live.py -m live -v

What it does and does not do:

* Synthetic vectors only: deterministic, 1024-dimensional, derived from text by a hash. No embedding
  provider and no LLM is called, no corpus text or PII is used, every record is marked
  ``synthetic=True``.
* It addresses only the EXACT six namespaces of two generated ``smoke<8 hex>`` workspaces
  (``tests/integration/pinecone_smoke.py``); any other namespace, including the default one, is
  refused in code before a request is sent. Application workspaces may never use ``smoke`` names.
* It never creates, deletes or reconfigures the physical index (no such operation exists in the
  guarded client; a static test scans these files). Cleanup deletes only the six owned namespaces,
  always runs, is verified by listing, and fails the run if anything remains.
* Namespace and record counts of non-smoke namespaces are compared before and after as a
  SUPPLEMENTARY check, not as proof; run it with no concurrent application writes.

The private delete-LSN diagnostic is a separate, unapproved file.
"""

import asyncio
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from lightrag.utils import compute_mdhash_id

from app.core.config import Settings, load_settings
from app.storage import pinecone_layout as layout
from tests.integration import pinecone_smoke as smoke

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[2]
DIM = smoke.PROVISIONAL_DIMENSION
RELATION_FIELDS = {"src_id", "tgt_id", "source_id"}
ENTITY_FIELDS = {"entity_name", "source_id"}


@pytest.fixture(scope="module")
def settings() -> Settings:
    loaded = load_settings(ROOT / ".env")
    reason = smoke.check_gate(os.environ, loaded)
    if reason is not None:
        pytest.skip(reason)
    return loaded


@pytest.fixture(scope="module")
def session(settings: Settings) -> Iterator[smoke.SmokeSession]:
    """Preflight, guarded run, and a cleanup that always runs (even after a failed test)."""
    with smoke.smoke_session(settings) as active:
        yield active


def vec(text: str) -> list[float]:
    return smoke.synthetic_vector(text, DIM)


def test_index_is_validated_and_data_round_trips_across_namespaces(
    session: smoke.SmokeSession,
) -> None:
    async def scenario() -> None:
        chunks = session.adapter(session.workspace_a, "chunks")
        entities = session.adapter(session.workspace_a, "entities", ENTITY_FIELDS)
        await asyncio.gather(chunks.initialize(), entities.initialize())  # validates the index
        await chunks.upsert(
            {f"chunk-{i:02d}": session.item(f"synthetic record {i}") for i in range(20)}
        )
        await entities.upsert(
            {
                compute_mdhash_id(f"E{i}", prefix="ent-"): session.item(
                    f"entity {i}", entity_name=f"E{i}", source_id="c"
                )
                for i in range(5)
            }
        )
        await chunks.index_done_callback()  # raises if no log position is reported
        await entities.index_done_callback()
        hits = await chunks.query("synthetic record 3", 5, vec("synthetic record 3"))
        assert hits and hits[0]["id"] == "chunk-03" and hits[0]["distance"] >= 0.99
        assert all(h["id"].startswith("chunk-") for h in hits), "entities must not leak"
        assert hits[0]["synthetic"] is True and layout.RESERVED_FLAG not in hits[0]
        assert len(await chunks.get_by_ids([f"chunk-{i:02d}" for i in range(20)])) == 20
        assert await entities.get_by_id("chunk-00") is None
        vectors = await chunks.get_vectors_by_ids(["chunk-00"])
        assert vectors["chunk-00"] == pytest.approx(vec("synthetic record 0"), abs=1e-5)
        await asyncio.gather(chunks.finalize(), entities.finalize())

    asyncio.run(scenario())


def test_workspaces_are_isolated(session: smoke.SmokeSession) -> None:
    async def scenario() -> None:
        other = session.adapter(session.workspace_b, "chunks")
        await other.initialize()
        assert await other.is_empty() is True
        assert await other.get_by_id("chunk-00") is None
        await other.finalize()

    asyncio.run(scenario())


def test_delete_by_id_is_confirmed_and_hides_the_barrier(session: smoke.SmokeSession) -> None:
    async def scenario() -> None:
        chunks = session.adapter(session.workspace_a, "chunks")
        await chunks.initialize()
        await chunks.delete(["chunk-00", "chunk-01"])
        await chunks.index_done_callback()  # raises PineconeConsistencyError if not confirmed
        strict = await chunks.get_by_ids_strict(["chunk-00", "chunk-01", "chunk-02"])
        assert strict[0] is None and strict[1] is None and strict[2] is not None
        found = {h["id"] for h in await chunks.query("x", 50, layout.probe_vector(DIM))}
        assert "chunk-00" not in found and "chunk-01" not in found
        assert layout.BARRIER_ID not in found
        await chunks.finalize()

    asyncio.run(scenario())


def test_relation_deletion_by_filter_is_confirmed_for_all_matches(
    session: smoke.SmokeSession,
) -> None:
    async def scenario() -> None:
        rels = session.adapter(session.workspace_a, "relationships", RELATION_FIELDS)
        await rels.initialize()
        pairs = [("Acme", f"T{i}") for i in range(6)] + [(f"S{i}", "Acme") for i in range(4)]
        pairs += [("Beta", "Gamma"), ("Gamma", "Delta")]
        await rels.upsert(
            {
                compute_mdhash_id(s + t, prefix="rel-"): session.item(
                    f"{s}->{t}", src_id=s, tgt_id=t, source_id="c"
                )
                for s, t in pairs
            }
        )
        await rels.index_done_callback()
        selector = {"$and": [layout.LIVE_FILTER, layout.relation_filter("Acme")]}
        namespace = session.namespace(session.workspace_a, "relationships")
        client = await session.open_client()
        try:
            probe = layout.probe_vector(DIM)
            before = await client.query(namespace, probe, 100, selector)
            assert len(before.matches) == 10, "the existence probe can find the matches"
            await rels.delete_entity_relation("Acme")
            after = await client.query(namespace, probe, 100, selector)
            assert after.matches == []
        finally:
            await client.close()
        # The 0.2 similarity threshold still applies, and the probe vector scores only about +0.09
        # and -0.02 against the two survivors, so it can never return them. Verify them by exact
        # ID, and by querying each with its own vector (a record is its own nearest neighbour).
        survivors = pairs[10:]
        acme_ids = [compute_mdhash_id(s + t, prefix="rel-") for s, t in pairs[:10]]
        kept_ids = [compute_mdhash_id(s + t, prefix="rel-") for s, t in survivors]
        assert await rels.get_by_ids_strict(acme_ids) == [None] * 10
        kept = await rels.get_by_ids_strict(kept_ids)
        assert all(record is not None for record in kept)
        assert {(r["src_id"], r["tgt_id"]) for r in kept if r} == set(survivors)
        for src, tgt in survivors:
            found = await rels.query("x", 50, vec(f"{src}->{tgt}"))
            assert (src, tgt) in {(r["src_id"], r["tgt_id"]) for r in found}
        await rels.finalize()

    asyncio.run(scenario())


def test_drop_clears_only_its_own_namespace(session: smoke.SmokeSession) -> None:
    async def scenario() -> None:
        mine = session.adapter(session.workspace_b, "chunks")
        keep = session.adapter(session.workspace_a, "entities", ENTITY_FIELDS)
        await asyncio.gather(mine.initialize(), keep.initialize())
        await mine.upsert({"chunk-b1": session.item("b one")})
        await mine.index_done_callback()
        assert await mine.is_empty() is False
        assert await mine.drop() == {"status": "success", "message": "data dropped"}
        assert await mine.is_empty() is True
        assert await keep.is_empty() is False, "another smoke namespace must be untouched"
        await asyncio.gather(mine.finalize(), keep.finalize())

    asyncio.run(scenario())


def test_flushed_data_survives_a_new_client_and_a_crash_loses_only_the_buffer(
    session: smoke.SmokeSession,
) -> None:
    async def scenario() -> None:
        first = session.adapter(session.workspace_a, "chunks")
        await first.initialize()
        await first.upsert({"chunk-new": session.item("flushed before restart")})
        await first.index_done_callback()
        await first.upsert({"chunk-lost": session.item("never flushed")})
        del first  # simulated crash: no finalize, the buffer is gone
        second = session.adapter(session.workspace_a, "chunks")
        await second.initialize()  # a brand-new SDK client
        assert await second.get_by_id("chunk-new") is not None
        assert await second.get_by_id("chunk-lost") is None
        await second.finalize()

    asyncio.run(scenario())


def test_nothing_outside_the_six_namespaces_was_addressed(session: smoke.SmokeSession) -> None:
    """Every call the guard recorded named an owned namespace (the guard also enforces it)."""
    addressed: Any = {ns for client in session.clients for _, ns in client.calls if ns}
    assert addressed and addressed <= session.owned.names
