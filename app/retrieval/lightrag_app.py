"""Builds the production LightRAG instance for small-sample indexing (Task 19).

Reuses the same stores Task 17 (Pinecone) and Task 18 (Neo4j, the database guard) verified: JSON
KV/status, Neo4j graph, the registered Pinecone vector adapter. The workspace is always passed
explicitly by the caller — a dedicated Task 19 sample workspace, never the configured production
default — so this controlled, approved sample can never mix with (or be mistaken for) the real
corpus index.
"""

from pathlib import Path
from typing import Any

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc

from app.storage.pinecone_vector import ADAPTER_NAME


def llm_cache_identity_name(
    *,
    chat_model: str,
    reasoning_effort: str | None,
    output_token_param: str,
    max_output_tokens: int,
    fallback_max_output_tokens: int | None,
) -> str:
    """The string LightRAG hashes into every LLM cache key as the "model" (Task 19, 2026-12-11).

    LightRAG's cache key (``get_llm_cache_identity``) is role/binding/model/host plus the prompt
    text, and takes the model from ``llm_model_name`` -- which silently defaults to
    ``"gpt-4o-mini"`` and says nothing about the real chat model or how it was called. Encoding
    the model AND the generation policy here means a change to any of them yields different
    cache keys, so an entry produced under one configuration is never replayed under another,
    even within one workspace. Only policy-level settings are included, not the per-call limit
    the adaptive fallback chooses: a response accepted under (3000, fallback 6000) is valid
    whichever of the two limits produced it.
    """
    return (
        f"{chat_model}|reasoning_effort={reasoning_effort or 'provider-default'}"
        f"|output_token_param={output_token_param}|max_output_tokens={max_output_tokens}"
        f"|fallback_max_output_tokens={fallback_max_output_tokens or 'none'}"
    )


def build_sample_lightrag(
    *,
    workspace: str,
    working_dir: Path,
    embedding_func: EmbeddingFunc,
    llm_model_func: Any,
    llm_model_name: str,
    cosine_threshold: float = 0.2,
    entity_extract_max_gleaning: int = 0,
    cache_extraction: bool = True,
    max_async: int | None = None,
) -> LightRAG:
    """A LightRAG instance over the production stores, scoped to ``workspace``.

    Construction alone never connects to Neo4j or Pinecone; that happens only in
    ``initialize_storages()``, called separately once every approval gate has been checked.

    ``entity_extract_max_gleaning`` defaults to 0 (LightRAG's own default is 1 additional pass
    per chunk): the dry-run cost report (``scripts/ingest.py``) prices exactly one extraction
    call per chunk, so this must match it, not LightRAG's default, or the real run would cost
    about double what was estimated and approved.

    ``cache_extraction=False`` matters when the extraction function differs by version: the cache
    is keyed by chunk text, so a search-only version's empty reply would be reused for an identical
    chunk that should be extracted. ``max_async`` limits concurrent model and embedding calls.
    """
    limits: dict[str, Any] = {}
    if max_async is not None:
        limits = {"llm_model_max_async": max_async, "embedding_func_max_async": max_async}
    return LightRAG(
        enable_llm_cache_for_entity_extract=cache_extraction,
        **limits,
        working_dir=str(working_dir),
        workspace=workspace,
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="Neo4JStorage",
        vector_storage=ADAPTER_NAME,
        embedding_func=embedding_func,
        llm_model_func=llm_model_func,
        llm_model_name=llm_model_name,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": cosine_threshold},
        entity_extract_max_gleaning=entity_extract_max_gleaning,
    )
