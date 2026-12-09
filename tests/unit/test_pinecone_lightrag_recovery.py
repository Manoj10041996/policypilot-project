"""LightRAG's own reprocessing contract with the Pinecone adapter (Task 17), run offline.

Real ``LightRAG`` pipeline, JSON document-status storage in a temporary directory, the adapter on an
in-memory fake index, a fake LLM that extracts nothing and a stub tokenizer (no network). It checks
what the adapter's documentation claims about recovery:

* LightRAG flushes every derived store (including the vectors) BEFORE it writes PROCESSED, so a
  document whose vector flush failed is never recorded as PROCESSED;
* a FAILED document is NOT retried automatically (LightRAG requires an explicit manual retry), but
  a document left PROCESSING, which is what a crash leaves, is reset to PENDING and reprocessed on
  the next run, and the re-flush lands exactly the same ids (idempotent);
* the adapter's buffer is discarded on abort (``drop_pending_index_ops``), never re-flushed stale.

An in-process test cannot kill the process: the crash is represented by its durable aftermath (a
PROCESSING status and no vectors). Whether the document-status storage itself survives a real crash
is the status storage's concern and is not tested here.
"""

import contextlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.utils import EmbeddingFunc, Tokenizer

from app.storage import pinecone_vector as pv
from app.storage.pinecone_index import PineconeRequestError
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_registry_fixture import restore_lightrag_registries  # noqa: F401
from tests.unit.pinecone_harness import DIM, Harness, vector_for

TEXT = "Harborline policy synthetic sentence about disputes and deadlines. " * 3


class StubTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(c) for c in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def fake_embed(texts: list[str], **kwargs: Any) -> Any:
    return np.array([vector_for(t) for t in texts])


async def silent_llm(prompt: str, **kwargs: Any) -> str:
    return ""  # extracts no entities or relations: only chunk vectors are written


def build_rag(harness: Harness, working_dir: Path) -> LightRAG:
    return LightRAG(
        working_dir=str(working_dir),
        workspace="recover",
        vector_storage=pv.ADAPTER_NAME,
        embedding_func=EmbeddingFunc(
            embedding_dim=DIM, func=fake_embed, model_name="fake-embedding"
        ),
        llm_model_func=silent_llm,
        tokenizer=Tokenizer(model_name="stub", tokenizer=StubTokenizer()),
    )


async def statuses(rag: LightRAG) -> list[str]:
    docs = await rag.doc_status.get_docs_by_statuses(list(DocStatus))
    return [str(getattr(d.status, "value", d.status)) for d in docs.values()]


def test_lightrag_recovery_rules_with_the_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = Harness(monkeypatch)
    pv.register_pinecone_adapter()

    async def scenario() -> None:
        # 1. a vector flush fails: the document is NOT recorded as PROCESSED and the buffer is
        #    discarded by the abort path, so nothing stale can be flushed later
        first = build_rag(harness, tmp_path)
        await first.initialize_storages()
        harness.index.fail(
            "upsert", PineconeRequestError("Pinecone request rejected: Boom (HTTP 400)")
        )
        with contextlib.suppress(Exception):  # LightRAG may surface or log the flush failure
            await first.ainsert(TEXT)
        assert await statuses(first) == ["failed"]
        assert harness.real_ids("recover", "chunks") == set()
        assert await first.chunks_vdb.has_pending_index_ops() is False, "abort drops the buffer"
        await (
            first.finalize_storages()
        )  # stop its background workers (the crash is simulated below)

        # 2. LightRAG does NOT retry a FAILED document on its own (explicit manual retry only)
        second = build_rag(harness, tmp_path)
        await second.initialize_storages()
        await second.apipeline_process_enqueue_documents()
        assert await statuses(second) == ["failed"]
        assert harness.real_ids("recover", "chunks") == set()

        # 3. a document left PROCESSING (what a process crash leaves: the status is durable, the
        #    unflushed vectors are gone) IS resumed automatically on the next run
        failed = await second.doc_status.get_docs_by_statuses([DocStatus.FAILED])
        ((doc_id, record),) = failed.items()
        crash_state = {**asdict(record), "status": DocStatus.PROCESSING, "error_msg": None}
        await second.doc_status.upsert({doc_id: crash_state})
        await second.doc_status.index_done_callback()
        await second.finalize_storages()

        third = build_rag(harness, tmp_path)
        await third.initialize_storages()
        await third.apipeline_process_enqueue_documents()
        assert await statuses(third) == ["processed"]
        landed = harness.real_ids("recover", "chunks")
        assert landed and all("-chunk-" in i for i in landed)
        await third.finalize_storages()

        # 4. re-processing the same text addresses the same ids (the flush is idempotent)
        fourth = build_rag(harness, tmp_path)
        await fourth.initialize_storages()
        await fourth.ainsert(TEXT)
        assert harness.real_ids("recover", "chunks") == landed
        await fourth.finalize_storages()

    run_async(scenario())
