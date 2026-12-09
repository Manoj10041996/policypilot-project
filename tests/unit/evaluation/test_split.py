import hashlib
import json
from pathlib import Path

import pytest

from app.evaluation.dataset import load_dataset
from app.evaluation.split import (
    ALGORITHM,
    SplitError,
    SplitManifest,
    build_split,
    read_manifest,
    verify_manifest,
    write_manifest,
)
from tests.unit.evaluation.builders import question_row, typed_rows, write_jsonl

COUNTS = {"fact": 20, "as_of": 10, "conflict": 4, "database": 2, "rare": 1}


def _dataset(tmp_path: Path, counts: dict[str, int] = COUNTS):  # type: ignore[no-untyped-def]
    return load_dataset(write_jsonl(tmp_path / "q.jsonl", typed_rows(counts)))


def test_split_is_exhaustive_disjoint_and_stratified(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    split = build_split(dataset, seed=7)
    dev, held = set(split.development_ids), set(split.heldout_ids)
    assert dev | held == {i.id for i in dataset.inputs}
    assert dev & held == set()
    # held-out count per type = (3n+5)//10, at least 1 when n >= 2, none when n == 1
    expected = {"fact": 6, "as_of": 3, "conflict": 1, "database": 1, "rare": 0}
    for qtype, want in expected.items():
        got = sum(1 for i in held if i.startswith(f"{qtype}-"))
        assert got == want, qtype


def test_heldout_count_is_thirty_percent_rounded_half_up_per_type(tmp_path: Path) -> None:
    counts = {"a": 8, "b": 5, "c": 3, "d": 15, "e": 25}  # 2.4, 1.5, 0.9, 4.5, 7.5 held out
    split = build_split(_dataset(tmp_path, counts), seed=1)
    got = {t: sum(1 for i in split.heldout_ids if i.startswith(f"{t}-")) for t in counts}
    assert got == {"a": 2, "b": 2, "c": 1, "d": 5, "e": 8}


def test_split_is_deterministic_and_seed_dependent(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    assert build_split(dataset, seed=7) == build_split(dataset, seed=7)
    assert build_split(dataset, seed=7).heldout_ids != build_split(dataset, seed=8).heldout_ids


def test_split_does_not_depend_on_file_order(tmp_path: Path) -> None:
    rows = typed_rows(COUNTS)
    a = load_dataset(write_jsonl(tmp_path / "a.jsonl", rows))
    b = load_dataset(write_jsonl(tmp_path / "b.jsonl", list(reversed(rows))))
    assert build_split(a, seed=3).heldout_ids == build_split(b, seed=3).heldout_ids


def test_a_question_keeps_its_side_when_other_questions_are_added_to_other_types(
    tmp_path: Path,
) -> None:
    base = build_split(_dataset(tmp_path), seed=5)
    more = build_split(_dataset(tmp_path, {**COUNTS, "new": 10}), seed=5)
    assert {i for i in base.heldout_ids if i.startswith("fact-")} == {
        i for i in more.heldout_ids if i.startswith("fact-")
    }


def test_manifest_records_ids_hash_algorithm_and_seed_only(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    path = tmp_path / "split.json"
    write_manifest(build_split(dataset, seed=7), path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert set(raw) == {
        "algorithm",
        "dataset_sha256",
        "development_ids",
        "digest",
        "heldout_ids",
        "seed",
    }
    assert raw["algorithm"] == ALGORITHM
    assert raw["dataset_sha256"] == dataset.sha256
    text = path.read_text(encoding="utf-8")
    assert "widgets" not in text and "GOLD" not in text  # ids only: no questions, no gold


def test_manifest_round_trips_and_verifies(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    path = tmp_path / "split.json"
    write_manifest(build_split(dataset, seed=7), path)
    manifest = read_manifest(path)
    verify_manifest(manifest, dataset)


def test_manifest_cannot_be_overwritten(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    path = tmp_path / "split.json"
    write_manifest(build_split(dataset, seed=7), path)
    with pytest.raises(SplitError, match="exists"):
        write_manifest(build_split(dataset, seed=8), path)


def test_tampered_manifest_is_detected(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    path = tmp_path / "split.json"
    write_manifest(build_split(dataset, seed=7), path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    moved = raw["heldout_ids"].pop()
    raw["development_ids"].append(moved)
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SplitError, match="digest"):
        read_manifest(path)


def test_changed_dataset_is_detected(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    manifest = build_split(dataset, seed=7)
    other = load_dataset(
        write_jsonl(tmp_path / "o.jsonl", [*typed_rows(COUNTS), question_row("x")])
    )
    with pytest.raises(SplitError, match="dataset"):
        verify_manifest(manifest, other)


def test_manifest_that_no_longer_matches_the_algorithm_is_detected(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    manifest = build_split(dataset, seed=7)
    swapped = SplitManifest(
        algorithm=manifest.algorithm,
        seed=manifest.seed,
        dataset_sha256=manifest.dataset_sha256,
        development_ids=manifest.heldout_ids,
        heldout_ids=manifest.development_ids,
    )
    with pytest.raises(SplitError, match="recomput"):
        verify_manifest(swapped, dataset)


def test_ranking_uses_sha256_of_seed_and_id(tmp_path: Path) -> None:
    """Pin the documented algorithm: held-out are the lowest sha256(f'{seed}:{id}') per type."""
    dataset = _dataset(tmp_path, {"fact": 10})
    ids = [i.id for i in dataset.inputs]
    ranked = sorted(ids, key=lambda i: (hashlib.sha256(f"9:{i}".encode()).hexdigest(), i))
    assert set(build_split(dataset, seed=9).heldout_ids) == set(ranked[:3])
