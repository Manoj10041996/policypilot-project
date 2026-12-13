"""Two embedding models scored on the same production chunks; only corpus and question text
ever leaves the machine, and nothing is paid for twice."""

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from app.core.config import ConfigurationError
from app.evaluation.index_comparison import (
    MEASUREMENT_CAP,
    VectorCache,
    measurement_cap,
    production_pool,
    score_models,
)
from app.ingestion.chunking import ChunkConfig
from tests.unit import release_builders as build

CONFIG = ChunkConfig(target_chars=1500, overlap_chars=150)


def test_the_pool_is_the_production_chunks_of_every_indexable_version(tmp_path: Path) -> None:
    pool, left_out = production_pool(build.build_baseline(tmp_path), CONFIG)
    assert left_out == 0 and pool.chunks
    for chunk in pool.chunks:
        assert pool.texts[chunk.doc_id, chunk.version][chunk.start : chunk.end] == chunk.text
    assert len({c.chunk_id for c in pool.chunks}) == len(pool.chunks)


def test_a_cached_text_is_never_sent_again(tmp_path: Path) -> None:
    sent: list[list[str]] = []

    def embed(texts: Sequence[str]) -> np.ndarray:
        sent.append(list(texts))
        return np.array([[float(len(t)), 1.0] for t in texts])

    cache = VectorCache(tmp_path / "v.npz", identity="model:2")
    first = cache.vectors(["aa", "b", "aa"], embed, batch=1)
    assert sent == [["aa"], ["b"]] and first.shape == (3, 2)
    again = VectorCache(tmp_path / "v.npz", identity="model:2")
    assert np.array_equal(again.vectors(["b", "aa"], embed, batch=8), first[[1, 0]])
    assert sent == [["aa"], ["b"]]
    other = VectorCache(tmp_path / "v.npz", identity="model:3")  # another model or dimension
    other.vectors(["aa"], embed, batch=8)
    assert sent[-1] == ["aa"]


def test_identical_vectors_score_identically() -> None:
    from app.evaluation.dataset import GoldCitation
    from app.evaluation.embedding.chunking import Chunk
    from app.evaluation.embedding.labels import CitationLabel, CitationStatus, QuestionLabels

    chunks = [Chunk("D", 1, n, 0, 1, "x", "0" * 64) for n in range(3)]
    citation = GoldCitation(doc_id="D", version=1, quote="x")
    label = CitationLabel(
        citation,
        CitationStatus.MATCHED,
        1,
        False,
        frozenset({chunks[2].chunk_id}),
        frozenset(),
    )
    labels = {q: QuestionLabels(q, (label,)) for q in ("Q1", "Q2")}
    vectors = np.eye(3)
    queries = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.5]])
    report = score_models(
        chunks, labels, ["Q1", "Q2"], {"a": (queries, vectors), "b": (queries, vectors)}
    )
    assert report["a"] == report["b"] and report["a"]["recall@1"] == 0.5
    assert report["b_minus_a"]["recall@10"]["point_pp"] == 0


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (Decimal("0.5"), Decimal("0.5")),
        (Decimal("3"), MEASUREMENT_CAP),
        (Decimal("0.2"), Decimal("0.2")),
    ],
)
def test_the_measurement_never_spends_more_than_was_approved(
    configured: Decimal, expected: Decimal
) -> None:
    assert Decimal("0.50") == MEASUREMENT_CAP
    assert measurement_cap(configured) == expected


def test_no_budget_means_no_spending() -> None:
    with pytest.raises(ConfigurationError):
        measurement_cap(None)
