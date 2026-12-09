from pathlib import Path

import pytest

from app.evaluation.embedding.pool import PoolError, PoolText, build_pool, load_pool_texts
from tests.unit.evaluation.builders import make_catalog


def test_pool_loads_quotable_texts_and_excludes_recognized_only_ocr(tmp_path: Path) -> None:
    path = make_catalog(
        tmp_path / "c.sqlite",
        [
            ("A", 1, "alpha text", "source_text"),
            ("A", 2, "alpha two", "source_text"),
            ("B", 1, "scan verified", "source_verified"),
            ("C", 1, "scan unverified", "recognized_only"),
        ],
    )
    texts, report = load_pool_texts(path)
    assert [(t.doc_id, t.version) for t in texts] == [("A", 1), ("A", 2), ("B", 1)]
    assert report.versions_total == 4 and report.included == 3
    assert report.excluded_recognized_only == 1
    assert "scan unverified" not in {t.text for t in texts}


def test_catalog_is_opened_read_only(tmp_path: Path) -> None:
    path = make_catalog(tmp_path / "c.sqlite", [("A", 1, "alpha", "source_text")])
    before = path.read_bytes()
    load_pool_texts(path)
    assert path.read_bytes() == before


def test_missing_catalog_is_a_pool_error(tmp_path: Path) -> None:
    with pytest.raises(PoolError):
        load_pool_texts(tmp_path / "absent.sqlite")


def test_build_pool_rejects_duplicate_identities() -> None:
    with pytest.raises(PoolError, match="duplicate"):
        build_pool([PoolText("A", 1, "x"), PoolText("A", 1, "y")])


def test_pool_chunks_are_grouped_by_exact_identity_and_fingerprinted() -> None:
    pool = build_pool(
        [PoolText("A", 1, "x" * 3000), PoolText("A", 2, "y" * 100)],
        chunk_target_chars=1200,
        chunk_overlap_chars=150,
    )
    assert {c.version for c in pool.chunks_for("A", 1)} == {1}
    assert len(pool.chunks_for("A", 2)) == 1
    assert pool.chunks_for("A", 3) == ()
    assert len(pool.fingerprint) == 64


def test_excluded_versions_are_listed_and_the_pool_is_described_with_counts_only(
    tmp_path: Path,
) -> None:
    from app.evaluation.embedding.pool import build_pool, describe_pool

    path = make_catalog(
        tmp_path / "c.sqlite",
        [("A", 1, "alpha text " * 20, "source_text"), ("C", 1, "scan", "recognized_only")],
    )
    texts, report = load_pool_texts(path)
    assert report.excluded_versions == ("C v1",)
    stats = describe_pool(texts, build_pool(texts), report)
    assert stats["documents_included"] == 1 and stats["included"] == 1
    assert stats["excluded_versions"] == ["C v1"] and stats["chunks"] == 1
    assert "alpha text" not in repr(stats)  # counts only: no document text
