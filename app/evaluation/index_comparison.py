"""Score two embedding models on the same chunks and questions (the approved measurement).

The pool is exactly what the index holds: the production chunks of every indexable version.
Chunks holding text that may not be quoted (``recognized_only`` OCR) are left out for both
models, so they are never sent to a provider. Retrieval is exact cosine similarity, so only the
embedding model differs. Vectors are cached by model identity and text, and saved after every
batch, so a stop loses nothing and nothing is paid for twice.
"""

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import numpy as np

from app.core.config import ConfigurationError
from app.evaluation.embedding.chunking import Chunk
from app.evaluation.embedding.labels import QuestionLabels
from app.evaluation.embedding.metrics import (
    METRIC_NAMES,
    QuestionScore,
    aggregate,
    paired_bootstrap,
    rank_chunks,
    score_question,
)
from app.evaluation.embedding.pool import Pool
from app.ingestion.catalog_build import select_versions
from app.ingestion.chunking import ChunkConfig, chunk_blocks
from app.ingestion.models import QUOTABLE, ParsedDocument
from app.storage.catalog import VersionCatalog

MEASUREMENT_CAP: Final = Decimal("0.50")  # approved total for this measurement, across tools
LEDGER: Final = Path("artifacts/measurement/usage.jsonl")
_SEED: Final = 20261209
_RESAMPLES: Final = 1000


def measurement_cap(configured: Decimal | None) -> Decimal:
    if configured is None:
        raise ConfigurationError("set POLICYPILOT_MAX_RUN_COST_USD for a paid measurement")
    return min(configured, MEASUREMENT_CAP)


def _quotable(document: ParsedDocument, start: int, end: int) -> bool:
    return all(
        block.citation_eligibility in QUOTABLE
        for block in document.blocks
        if block.char_start < end and block.char_end > start
    )


def production_pool(catalog_path: Path, config: ChunkConfig) -> tuple[Pool, int]:
    """``(pool, chunks left out)``."""
    texts: dict[tuple[str, int], str] = {}
    chunks: list[Chunk] = []
    left_out = 0
    keys = select_versions(catalog_path, include_provisional=True)
    with VersionCatalog.open(catalog_path) as catalog:
        for key in keys:
            document = catalog.document(key)
            doc_id, _, number = key.partition("@v")
            version = int(number)
            texts[doc_id, version] = document.canonical_text
            for index, piece in enumerate(chunk_blocks(document, config)):
                if not _quotable(document, piece.start, piece.end):
                    left_out += 1
                    continue
                digest = hashlib.sha256(piece.text.encode("utf-8")).hexdigest()
                chunks.append(
                    Chunk(doc_id, version, index, piece.start, piece.end, piece.text, digest)
                )
    identity = "".join(f"{c.chunk_id}:{c.text_sha256};" for c in chunks)
    fingerprint = hashlib.sha256(identity.encode()).hexdigest()
    return Pool(texts, tuple(chunks), fingerprint), left_out


class VectorCache:
    """Vectors by (model identity, text), kept in one file."""

    def __init__(self, path: Path, *, identity: str) -> None:
        self._path = path
        self._identity = identity
        self._vectors: dict[str, Any] = {}
        if path.is_file():
            with np.load(path) as stored:
                self._vectors = {name: stored[name] for name in stored.files}

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._identity}\n{text}".encode()).hexdigest()

    def vectors(
        self,
        texts: Sequence[str],
        embed: Callable[[Sequence[str]], Any],
        *,
        batch: int,
    ) -> Any:
        missing = list(dict.fromkeys(t for t in texts if self._key(t) not in self._vectors))
        for start in range(0, len(missing), batch):
            part = missing[start : start + batch]
            for text, vector in zip(part, embed(part), strict=True):
                self._vectors[self._key(text)] = np.asarray(vector, dtype=np.float64)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self._path, **self._vectors)
        return np.stack([self._vectors[self._key(t)] for t in texts])


def score_models(
    chunks: Sequence[Chunk],
    labels: Mapping[str, QuestionLabels],
    question_ids: Sequence[str],
    models: Mapping[str, tuple[Any, Any]],
) -> dict[str, Any]:
    """Metrics per model over the same questions, and the paired difference of the second from
    the first. ``models`` maps a name to ``(query vectors, chunk vectors)``."""
    by_id = {c.chunk_id: c for c in chunks}
    identifiers = [c.chunk_id for c in chunks]
    scores: dict[str, list[QuestionScore]] = {}
    for name, (queries, vectors) in models.items():
        ranked = rank_chunks(queries, vectors, identifiers, k=20)
        scores[name] = [
            score_question(row, labels[q], by_id)
            for q, row in zip(question_ids, ranked, strict=True)
        ]
    report: dict[str, Any] = {name: aggregate(items) for name, items in scores.items()}
    first, second = list(models)
    if len(question_ids) > 1:
        report["b_minus_a"] = {
            METRIC_NAMES[f.name]: paired_bootstrap(
                [getattr(s, f.name) for s in scores[first]],
                [getattr(s, f.name) for s in scores[second]],
                resamples=_RESAMPLES,
                seed=_SEED,
            ).to_dict()
            for f in fields(QuestionScore)
            if f.name in ("hit10", "rr20")
        }
    return report
