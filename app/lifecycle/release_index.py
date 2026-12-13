"""Keep a LightRAG index in step with a release: add new versions, remove stale ones.

The index lives in the release state's ``index`` folder, a copy of the previous state's index, so
only the changed versions are touched and earlier states keep theirs.

``open_offline_index`` uses file-backed stores, hash "embeddings" and no extraction model. It
proves that an index is maintained correctly without any paid call; it cannot answer questions.
A production index with real models would plug into the same ``LightRagIndex``.
"""

import hashlib
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any, Final

import numpy as np

from app.ingestion.chunking import ChunkConfig
from app.ingestion.models import ParsedDocument
from app.ingestion.sample_indexing import (
    IndexingNeedsAttentionError,
    ManifestEntry,
    build_plan,
    index_version,
    load_manifest,
    save_manifest,
    write_text_atomically,
)
from app.storage.lightrag_stores import initialize_offline_storages

MANIFEST_FILE: Final = "manifest.json"
IDENTITY_FILE: Final = "identity.txt"
OFFLINE_WORKSPACE: Final = "releases"
OFFLINE_IDENTITY: Final = "offline-hash"
OFFLINE_DIM: Final = 16
OFFLINE_CHUNKS: Final = ChunkConfig(target_chars=1200, overlap_chars=200)  # as scripts.ingest


class LightRagIndex:
    """One open LightRAG workspace and the manifest of the versions it holds."""

    def __init__(
        self,
        rag: Any,
        directory: Path,
        chunk_config: ChunkConfig,
        *,
        identity: str,
        embedding_dim: int,
    ) -> None:
        self.rag = rag
        self.identity = identity
        self._chunks = chunk_config
        self._dim = embedding_dim
        marker = directory / IDENTITY_FILE
        if not marker.is_file():
            write_text_atomically(marker, identity)
        elif marker.read_text(encoding="utf-8") != identity:
            raise IndexingNeedsAttentionError(
                f"the index was built as {marker.read_text(encoding='utf-8')!r}, not {identity!r}"
            )
        self._manifest_path = directory / MANIFEST_FILE
        self._manifest = load_manifest(self._manifest_path)

    def versions(self) -> tuple[str, ...]:
        return tuple(sorted(self._manifest))

    async def add(self, version_key: str, document: ParsedDocument) -> None:
        """Index one version; an identical, already indexed one costs nothing."""
        plan = build_plan(
            document,
            version_key,
            self._chunks,
            embedding_model=self.identity,
            embedding_dim=self._dim,
            chat_model=self.identity,
            max_output_tokens=1,
            reasoning_effort=None,
            output_token_param="max_tokens",
        )
        await index_version(self.rag, plan, self._manifest, self._manifest_path, retry_failed=True)

    async def remove(self, version_key: str) -> bool:
        return await remove_version(self.rag, version_key, self._manifest, self._manifest_path)


async def remove_version(
    rag: Any, version_key: str, manifest: dict[str, ManifestEntry], manifest_path: Path
) -> bool:
    """Delete a version's chunks, vectors and graph contributions; False if it was absent.

    The extraction cache is keyed by text, not by version, so it is purged chunk by chunk:
    entries go for every chunk text that no other indexed version also has.
    """
    status = await rag.doc_status.get_by_id(version_key)
    if status is None:
        if manifest.pop(version_key, None) is not None:  # a run stopped after the deletion
            save_manifest(manifest_path, manifest)
        return False
    stale = await _unshared_cache_ids(rag, version_key, status, manifest)
    result = await rag.adelete_by_doc_id(version_key, delete_llm_cache=False)
    if result.status != "success":
        raise IndexingNeedsAttentionError(
            f"{version_key}: LightRAG did not delete it ({result.status})"
        )
    if stale:
        await rag.llm_response_cache.delete(stale)
        await rag.llm_response_cache.index_done_callback()
    manifest.pop(version_key, None)
    save_manifest(manifest_path, manifest)
    return True


async def _chunk_rows(rag: Any, status: Any) -> list[Any]:
    rows = await rag.text_chunks.get_by_ids(list(status.get("chunks_list") or []))
    return [row for row in rows if row]


async def _unshared_cache_ids(
    rag: Any, version_key: str, status: Any, manifest: dict[str, ManifestEntry]
) -> list[str]:
    """Cache entries of this version's chunks whose text no other indexed version has."""
    kept_texts: set[str] = set()
    for other in manifest:
        if other == version_key:
            continue
        row = await rag.doc_status.get_by_id(other)
        if row is not None:
            kept_texts.update(chunk["content"] for chunk in await _chunk_rows(rag, row))
    return sorted(
        {
            cache_id
            for chunk in await _chunk_rows(rag, status)
            if chunk["content"] not in kept_texts
            for cache_id in chunk.get("llm_cache_list") or []
        }
    )


IndexOpener = Callable[[Path], AbstractAsyncContextManager[LightRagIndex]]


class _CharacterTokenizer:
    """One token per character: offline, with no vocabulary download."""

    def encode(self, content: str) -> list[int]:
        return [ord(char) for char in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


async def _hash_embedding(texts: list[str], **_: Any) -> Any:
    rows = [
        np.frombuffer(hashlib.sha256(t.encode("utf-8")).digest()[:OFFLINE_DIM], dtype=np.uint8)
        for t in texts
    ]
    values = np.stack(rows).astype(float) + 1.0
    return values / np.linalg.norm(values, axis=1, keepdims=True)


async def _no_extraction(prompt: str, **_: Any) -> str:
    return "<|COMPLETE|>"


@asynccontextmanager
async def open_offline_index(directory: Path) -> AsyncIterator[LightRagIndex]:
    # Imported here: the engine is large, and most callers of this module never open an index.
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc, Tokenizer

    logging.getLogger("lightrag").setLevel(logging.WARNING)
    rag = LightRAG(
        working_dir=str(directory),
        workspace=OFFLINE_WORKSPACE,
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="NetworkXStorage",
        vector_storage="NanoVectorDBStorage",
        embedding_func=EmbeddingFunc(
            embedding_dim=OFFLINE_DIM, func=_hash_embedding, model_name=OFFLINE_IDENTITY
        ),
        llm_model_func=_no_extraction,
        llm_model_name=OFFLINE_IDENTITY,
        tokenizer=Tokenizer(model_name="characters", tokenizer=_CharacterTokenizer()),
        entity_extract_max_gleaning=0,
    )
    await initialize_offline_storages(rag)
    try:
        yield LightRagIndex(
            rag, directory, OFFLINE_CHUNKS, identity=OFFLINE_IDENTITY, embedding_dim=OFFLINE_DIM
        )
    finally:
        await rag.finalize_storages()
