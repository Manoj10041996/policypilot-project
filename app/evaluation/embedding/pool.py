"""The retrieval pool: canonical texts of the baseline catalog, chunked.

Only quotable texts are included. Unverified OCR text (``recognized_only``) is excluded because it
may only help locate candidates and can never carry an exact citation (D57). The catalog is opened
read-only, and only SQL reads are issued; nothing from the Pinecone adapter or production
retrieval is used.
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from app.evaluation.embedding.budget import estimate_tokens
from app.evaluation.embedding.chunking import (
    DEFAULT_OVERLAP_CHARS,
    DEFAULT_TARGET_CHARS,
    Chunk,
    chunk_set_sha256,
    chunk_text,
)

QUOTABLE = ("source_text", "source_verified")


class PoolError(Exception):
    """The pool cannot be built from the catalog or the given texts."""


@dataclass(frozen=True)
class PoolText:
    doc_id: str
    version: int
    text: str


@dataclass(frozen=True)
class PoolLoadReport:
    versions_total: int
    included: int
    excluded_recognized_only: int
    excluded_versions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Pool:
    texts: dict[tuple[str, int], str]
    chunks: tuple[Chunk, ...]
    fingerprint: str

    def chunks_for(self, doc_id: str, version: int) -> tuple[Chunk, ...]:
        return tuple(c for c in self.chunks if c.doc_id == doc_id and c.version == version)


def load_pool_texts(catalog_path: Path) -> tuple[tuple[PoolText, ...], PoolLoadReport]:
    if not catalog_path.is_file():
        raise PoolError(f"catalog not found: {catalog_path.name}")
    try:
        connection = sqlite3.connect(f"{catalog_path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as error:
        raise PoolError(f"cannot open catalog read-only: {error}") from error
    try:
        rows = connection.execute(
            "SELECT v.doc_id, v.version, t.canonical_text, t.weakest_eligibility "
            "FROM document_versions v JOIN source_texts t ON t.text_id = v.text_id "
            "ORDER BY v.doc_id, v.version"
        ).fetchall()
    except sqlite3.Error as error:
        raise PoolError(f"cannot read catalog: {error}") from error
    finally:
        connection.close()
    texts = tuple(
        PoolText(d, v, text) for d, v, text, eligibility in rows if eligibility in QUOTABLE
    )
    excluded = tuple(f"{d} v{v}" for d, v, _, eligibility in rows if eligibility not in QUOTABLE)
    return texts, PoolLoadReport(len(rows), len(texts), len(excluded), excluded)


def build_pool(
    pool_texts: tuple[PoolText, ...] | list[PoolText],
    *,
    chunk_target_chars: int = DEFAULT_TARGET_CHARS,
    chunk_overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> Pool:
    texts: dict[tuple[str, int], str] = {}
    chunks: list[Chunk] = []
    for item in pool_texts:
        key = (item.doc_id, item.version)
        if key in texts:
            raise PoolError(f"duplicate identity in pool: {item.doc_id} v{item.version}")
        texts[key] = item.text
        chunks.extend(
            chunk_text(
                item.doc_id,
                item.version,
                item.text,
                target_chars=chunk_target_chars,
                overlap_chars=chunk_overlap_chars,
            )
        )
    chunk_tuple = tuple(chunks)
    return Pool(texts, chunk_tuple, chunk_set_sha256(chunk_tuple))


def describe_pool(
    texts: tuple[PoolText, ...], pool: Pool, report: PoolLoadReport
) -> dict[str, object]:
    """Counts only: versions, documents, characters, chunks and estimated tokens."""
    lengths = [len(c.text) for c in pool.chunks]
    unique = list(dict.fromkeys(c.text for c in pool.chunks))
    return {
        "versions_total": report.versions_total,
        "included": report.included,
        "excluded_recognized_only": report.excluded_recognized_only,
        "excluded_versions": list(report.excluded_versions),
        "documents_included": len({t.doc_id for t in texts}),
        "canonical_characters": sum(len(t.text) for t in texts),
        "chunks": len(pool.chunks),
        "unique_chunk_texts": len(unique),
        "chunk_characters_total": sum(lengths),
        "chunk_characters_unique": sum(len(t) for t in unique),
        "chunk_length_min_mean_max": (
            [min(lengths), round(sum(lengths) / len(lengths)), max(lengths)] if lengths else []
        ),
        "estimated_tokens_unique_chunks": sum(estimate_tokens(t) for t in unique),
        "chunk_set_sha256": pool.fingerprint,
    }
