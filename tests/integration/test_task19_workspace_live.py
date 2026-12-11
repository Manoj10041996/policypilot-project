"""Live readiness check for the dedicated "task19sample" workspace (Task 19), end to end across
every production store: OpenAI (through the budget-gated wrappers, incl. a fresh availability
probe), Pinecone, Neo4j and JSON KV/status storage.

Needs ``docker compose up -d neo4j``, ``NEO4J_PASSWORD``, ``PINECONE_API_KEY``,
``PINECONE_INDEX_NAME``, ``OPENAI_API_KEY``, ``POLICYPILOT_CHAT_MODEL``,
``POLICYPILOT_EMBEDDING_MODEL`` and a positive ``POLICYPILOT_MAX_RUN_COST_USD`` in ``.env``.
Inserts exactly one tiny, synthetic (never corpus-derived) probe document under
``task19sample``, confirms it is isolated from the configured production workspace, then deletes
it and verifies the deletion -- never an unrestricted delete, never real document text.

Run with: ``uv run pytest tests/integration/test_task19_workspace_live.py -m live``
"""

import asyncio
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from lightrag.exceptions import IndexFlushError
from neo4j import GraphDatabase

from app.core.config import Settings, load_settings
from app.retrieval.lightrag_app import build_sample_lightrag, llm_cache_identity_name
from app.retrieval.openai_models import (
    RunBudget,
    check_chat_availability,
    load_total_spent,
    make_chat_func,
    make_embedding_func,
)
from app.storage import pinecone_layout as layout
from app.storage.pinecone_index import open_index_client
from app.storage.pinecone_vector import register_pinecone_adapter
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_registry_fixture import restore_lightrag_registries  # noqa: F401

pytestmark = pytest.mark.live
ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = "task19sample"
USAGE_LOG = ROOT / "artifacts" / "task19" / "usage.jsonl"
PROBE_TEXT = (
    "Synthetic Task 19 workspace-isolation probe. This sentence is not real bank policy text "
    "and must never be treated as evidence. ENT_Task19Probe is a synthetic marker entity."
)


@pytest.fixture(scope="module")
def settings() -> Settings:
    loaded = load_settings(ROOT / ".env")
    if loaded.openai_api_key is None:
        pytest.skip("OPENAI_API_KEY is not configured")
    if loaded.pinecone_api_key is None or loaded.pinecone_index_name is None:
        pytest.skip("PINECONE_API_KEY/PINECONE_INDEX_NAME is not configured")
    if loaded.neo4j_password is None:
        pytest.skip("NEO4J_PASSWORD is not configured")
    if loaded.max_run_cost_usd is None:
        pytest.skip("POLICYPILOT_MAX_RUN_COST_USD is not configured")
    if loaded.chat_model is None or loaded.embedding_model is None:
        pytest.skip("POLICYPILOT_CHAT_MODEL/POLICYPILOT_EMBEDDING_MODEL is not configured")
    assert loaded.lightrag_workspace != WORKSPACE, (
        "the configured production workspace must never equal the dedicated sample workspace"
    )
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


def test_task19sample_workspace_round_trips_and_is_isolated_across_every_store(
    settings: Settings, driver: Any, tmp_path: Path
) -> None:
    from openai import AsyncOpenAI

    assert settings.openai_api_key is not None
    assert settings.pinecone_api_key is not None
    assert settings.pinecone_index_name is not None
    assert settings.chat_model is not None
    assert settings.embedding_model is not None
    assert settings.max_run_cost_usd is not None

    register_pinecone_adapter()
    client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value(), max_retries=0)
    budget = RunBudget(cap=settings.max_run_cost_usd, spent=load_total_spent(USAGE_LOG))
    probe_key = f"TASK19-WORKSPACE-PROBE-{uuid.uuid4().hex[:8]}@v1"

    # the Pinecone namespace is physically prefixed by THIS workspace, deterministically never
    # the configured production one -- proven without any extra network call
    chunks_namespace = layout.physical_namespace(WORKSPACE, "chunks")
    assert chunks_namespace != layout.physical_namespace(settings.lightrag_workspace, "chunks")

    async def scenario() -> None:
        availability = await check_chat_availability(
            client,
            model=settings.chat_model,  # type: ignore[arg-type]
            budget=budget,
            timeout=settings.request_timeout_seconds,
            usage_log=USAGE_LOG,
        )
        embedding_func = make_embedding_func(
            client,
            model=settings.embedding_model,  # type: ignore[arg-type]
            dimensions=1024,
            budget=budget,
            max_retries=settings.max_retries,
            timeout=settings.request_timeout_seconds,
            usage_log=USAGE_LOG,
            version_keys=(probe_key,),
        )
        chat_func = make_chat_func(
            client,
            model=settings.chat_model,  # type: ignore[arg-type]
            budget=budget,
            max_retries=settings.max_retries,
            timeout=settings.request_timeout_seconds,
            # matches the planned real-run allowance (scripts.ingest.DEFAULT_MAX_OUTPUT_TOKENS):
            # a smaller probe (200) left no room to complete, once gpt-6.1-terra's own reasoning
            # tokens are deducted from the same allowance -- a real finding, not a typo
            max_output_tokens=1500,
            usage_log=USAGE_LOG,
            version_keys=(probe_key,),
            output_token_param=availability.output_token_param,
        )
        rag = build_sample_lightrag(
            workspace=WORKSPACE,
            working_dir=tmp_path / "rag",
            embedding_func=embedding_func,
            llm_model_func=chat_func,
            llm_model_name=llm_cache_identity_name(
                chat_model=settings.chat_model,  # type: ignore[arg-type]
                reasoning_effort=None,
                output_token_param=availability.output_token_param,
                max_output_tokens=1500,
                fallback_max_output_tokens=None,
            ),
        )
        await rag.initialize_storages()
        inserted = False
        try:
            # Pinecone occasionally does not report a committed LSN on upsert (a known,
            # pre-existing limitation: app/storage/pinecone_vector.py's own module docstring);
            # the adapter correctly refuses to claim success rather than risk an unconfirmed
            # write, so this retries the whole insert a bounded number of times rather than
            # treating one such failure as a defect in this task's own code.
            last_error: Exception | None = None
            for _ in range(3):
                try:
                    await rag.ainsert_custom_chunks(PROBE_TEXT, [PROBE_TEXT], doc_id=probe_key)
                    inserted = True
                    last_error = None
                    break
                except IndexFlushError as error:
                    last_error = error
                    await asyncio.sleep(1.0)
            if last_error is not None:
                raise last_error

            status = await rag.doc_status.get_by_id(probe_key)
            assert status is not None
            assert status.get("status") == "processed"

            # Neo4j: the probe's own nodes are labelled with THIS workspace, live, right now
            live_count = driver.execute_query(
                f"MATCH (n:`{WORKSPACE}`) RETURN count(n) AS n"
            ).records[0]["n"]
            assert live_count > 0

            # Pinecone: a real vector now exists in task19sample's own namespace, checked
            # through a SEPARATE client/connection than the one LightRAG's own adapter used. A
            # bounded poll, not an unbounded one: Pinecone reads are eventually consistent even
            # after the adapter's own write-side confirmation (module docstring,
            # app/storage/pinecone_vector.py). ``query`` (not ``fetch``-by-guessed-id) is used
            # deliberately: LightRAG's internal chunk-id hash input is its own implementation
            # detail, never reverse-engineered here.
            index_client = await open_index_client(
                api_key=settings.pinecone_api_key.get_secret_value(),  # type: ignore[union-attr]
                index_name=settings.pinecone_index_name,  # type: ignore[arg-type]
                timeout=settings.request_timeout_seconds,
            )
            try:
                match_count = 0
                for _ in range(10):
                    outcome = await index_client.query(
                        chunks_namespace, [0.0] * 1024, top_k=5, filter={}
                    )
                    match_count = len(outcome.matches)
                    if match_count > 0:
                        break
                    await asyncio.sleep(0.5)
                assert match_count > 0, "no vector visible after a 5s bounded consistency wait"
            finally:
                await index_client.close()
        finally:
            await rag.adelete_by_doc_id(probe_key)
            if inserted:
                confirmed_gone = await rag.doc_status.get_by_id(probe_key)
                assert confirmed_gone is None
            await rag.finalize_storages()

    run_async(scenario())

    # cleanup verified independently, after storages are finalized, not just asserted inline
    remaining = driver.execute_query(f"MATCH (n:`{WORKSPACE}`) RETURN count(n) AS n").records[0][
        "n"
    ]
    assert remaining == 0
