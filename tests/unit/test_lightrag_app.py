"""The production LightRAG instance builder for small-sample indexing (Task 19), offline.

Construction only (never ``initialize_storages()``, so no Neo4j/Pinecone connection is ever
attempted here); real connections are exercised only by the approved dry-run/execute paths.
"""

from pathlib import Path

from app.retrieval.lightrag_app import build_sample_lightrag
from app.storage import pinecone_vector as pv
from tests.unit.lightrag_fakes import embedding_func, extracting_llm
from tests.unit.lightrag_registry_fixture import restore_lightrag_registries  # noqa: F401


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
