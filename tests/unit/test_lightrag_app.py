"""The production LightRAG instance builder for small-sample indexing (Task 19), offline.

Construction only (never ``initialize_storages()``, so no Neo4j/Pinecone connection is ever
attempted here); real connections are exercised only by the approved dry-run/execute paths.
"""

import socket
from pathlib import Path
from typing import NoReturn

import pytest
from lightrag.utils import Tokenizer

from app.retrieval.lightrag_app import build_sample_lightrag
from app.storage import pinecone_vector as pv
from tests.unit.lightrag_fakes import StubTokenizer, embedding_func, extracting_llm
from tests.unit.lightrag_registry_fixture import restore_lightrag_registries  # noqa: F401

DUMMY_PINECONE_KEY = "dummy-pinecone-key-for-offline-tests"  # not a credential; never sent anywhere


@pytest.fixture(autouse=True)
def dummy_storage_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give LightRAG's fail-fast startup checks dummy settings, independent of any ``.env``.

    ``lightrag.lightrag`` calls ``load_dotenv(".env")`` on import, so a developer's real
    ``PINECONE_API_KEY`` and ``NEO4J_*`` silently satisfied the checks locally while credential-free
    CI failed. The values set here are placeholders pointing at a non-resolvable host; the Pinecone
    client opener is replaced by a function that fails the test, so construction can never reach
    either service (the offline network guard blocks sockets too).

    ``build_sample_lightrag`` passes no tokenizer, so LightRAG would build its default
    ``TiktokenTokenizer``, which downloads its vocabulary on a cold cache (as in CI; a developer's
    populated cache hid it). Only that construction is replaced here, by the offline stub the
    other LightRAG tests use; production still gets the real tokenizer.
    """
    monkeypatch.setenv("PINECONE_API_KEY", DUMMY_PINECONE_KEY)
    monkeypatch.setenv("NEO4J_URI", "bolt://neo4j.invalid:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "dummy-user")
    monkeypatch.setenv("NEO4J_PASSWORD", "dummy-password-for-offline-tests")  # not a credential

    def forbidden_client_opener(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("construction must not open a Pinecone client")

    monkeypatch.setattr(
        pv.PineconeVectorDBStorage, "client_opener", staticmethod(forbidden_client_opener)
    )

    def offline_tokenizer(*args: object, **kwargs: object) -> Tokenizer:
        return Tokenizer(model_name="stub", tokenizer=StubTokenizer())

    monkeypatch.setattr("lightrag.lightrag.TiktokenTokenizer", offline_tokenizer)


def test_build_sample_lightrag_uses_the_given_workspace_and_production_stores(
    tmp_path: Path,
) -> None:
    pv.register_pinecone_adapter()
    rag = build_sample_lightrag(
        workspace="task19sample",
        working_dir=tmp_path,
        embedding_func=embedding_func(),
        llm_model_func=extracting_llm,
        llm_model_name="fake-model|identity",
    )
    assert rag.workspace == "task19sample"
    assert rag.kv_storage == "JsonKVStorage"
    assert rag.doc_status_storage == "JsonDocStatusStorage"
    assert rag.graph_storage == "Neo4JStorage"
    assert rag.vector_storage == pv.ADAPTER_NAME
    # must match the dry-run report's "one extraction call per chunk" pricing, not LightRAG's
    # own default (1 additional gleaning pass per chunk), or a real run would cost about double
    # what was estimated and approved
    assert rag.entity_extract_max_gleaning == 0


def test_build_sample_lightrag_sets_the_configured_cosine_threshold(tmp_path: Path) -> None:
    pv.register_pinecone_adapter()
    rag = build_sample_lightrag(
        workspace="task19sample",
        working_dir=tmp_path,
        embedding_func=embedding_func(),
        llm_model_func=extracting_llm,
        llm_model_name="fake-model|identity",
        cosine_threshold=0.3,
    )
    assert rag.vector_db_storage_cls_kwargs["cosine_better_than_threshold"] == 0.3


def test_build_sample_lightrag_allows_an_explicit_gleaning_override(tmp_path: Path) -> None:
    pv.register_pinecone_adapter()
    rag = build_sample_lightrag(
        workspace="task19sample",
        working_dir=tmp_path,
        embedding_func=embedding_func(),
        llm_model_func=extracting_llm,
        llm_model_name="fake-model|identity",
        entity_extract_max_gleaning=1,
    )
    assert rag.entity_extract_max_gleaning == 1


def test_build_sample_lightrag_still_refuses_to_start_without_a_pinecone_credential(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The dummy key above must not weaken production fail-fast startup validation."""
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    pv.register_pinecone_adapter()
    with pytest.raises(ValueError, match="PINECONE_API_KEY") as caught:
        build_sample_lightrag(
            workspace="task19sample",
            working_dir=tmp_path,
            embedding_func=embedding_func(),
            llm_model_func=extracting_llm,
            llm_model_name="fake-model|identity",
        )
    assert DUMMY_PINECONE_KEY not in str(caught.value)


def test_sample_lightrag_tests_run_behind_the_offline_network_guard() -> None:
    with pytest.raises(RuntimeError, match="network access is blocked"):
        socket.create_connection(("pinecone.invalid", 443))


def test_cache_identity_name_encodes_the_model_and_every_generation_setting() -> None:
    from app.retrieval.lightrag_app import llm_cache_identity_name

    base = dict(
        chat_model="m",
        reasoning_effort="none",
        output_token_param="max_completion_tokens",
        max_output_tokens=3000,
        fallback_max_output_tokens=6000,
    )
    names = {llm_cache_identity_name(**base)}  # type: ignore[arg-type]
    for field, other in [
        ("chat_model", "m2"),
        ("reasoning_effort", "low"),
        ("reasoning_effort", None),
        ("output_token_param", "max_tokens"),
        ("max_output_tokens", 1500),
        ("fallback_max_output_tokens", None),
        ("fallback_max_output_tokens", 9000),
    ]:
        names.add(llm_cache_identity_name(**{**base, field: other}))  # type: ignore[arg-type]
    assert len(names) == 8  # the base plus seven distinct variants, no collisions
    assert "gpt-4o-mini" not in llm_cache_identity_name(**base)  # type: ignore[arg-type]


def test_sample_lightrag_cache_identity_is_the_given_name_not_lightrags_default(
    tmp_path: Path,
) -> None:
    pv.register_pinecone_adapter()
    rag = build_sample_lightrag(
        workspace="task19sample",
        working_dir=tmp_path,
        embedding_func=embedding_func(),
        llm_model_func=extracting_llm,
        llm_model_name="gpt-6.1-terra|reasoning_effort=none",
    )
    assert rag.llm_model_name == "gpt-6.1-terra|reasoning_effort=none"
    identity = rag._build_global_config()["llm_cache_identities"]["extract"]
    assert identity["model"] == "gpt-6.1-terra|reasoning_effort=none"
