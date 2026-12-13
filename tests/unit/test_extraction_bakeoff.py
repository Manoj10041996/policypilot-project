"""The local-model extraction benchmark's scoring: pure functions, no model and no network."""

import json
from pathlib import Path

import pytest

from scripts import extraction_bakeoff
from scripts.extraction_bakeoff import Extraction, compare, split_prompt


def extraction(entities: list[str], relations: list[tuple[str, str]]) -> Extraction:
    return Extraction(
        entities=frozenset(entities),
        relations=frozenset(frozenset(pair) for pair in relations),
        complete=True,
        bad_lines=0,
    )


def test_the_cached_prompt_splits_back_into_user_and_system_parts() -> None:
    user, system = split_prompt("---Task---\nExtract.\n---Role---\nYou are a specialist.")
    assert user == "---Task---\nExtract." and system.startswith("---Role---")


def test_overlap_is_measured_against_the_reference_and_names_ignore_case() -> None:
    reference = extraction(["claims team", "regulation e"], [("claims team", "regulation e")])
    candidate = extraction(
        ["claims team", "mars base"], [("regulation e", "claims team"), ("x", "y")]
    )
    scores = compare(candidate, reference, text="The Claims Team follows Regulation E.")
    assert scores["entity_recall"] == 0.5 and scores["entity_precision"] == 0.5
    assert scores["relation_recall"] == 1.0
    assert scores["grounded"] == 0.5  # "mars base" is not in the text


def test_an_empty_extraction_scores_zero_without_dividing_by_zero() -> None:
    empty = extraction([], [])
    scores = compare(empty, extraction(["a"], []), text="a")
    assert (scores["entity_recall"], scores["entity_precision"], scores["grounded"]) == (0, 0, 0)


@pytest.mark.parametrize(("count", "procedures", "minutes"), [(3, 2, 1), (4, 2, 2), (8, 4, 4)])
def test_the_sample_holds_the_number_asked_for_with_procedures_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, procedures: int, minutes: int
) -> None:
    documents = [f"CPS-SOP-{n}@v1" for n in range(201, 206)]
    documents += [f"CCC-MIN-202{n}-01@v1" for n in range(5)]
    chunks = {f"chunk-{d}": {"full_doc_id": d, "content": "text"} for d in documents}
    cache = {
        c: {"cache_type": "extract", "chunk_id": c, "original_prompt": "p", "return": "r"}
        for c in chunks
    }
    (tmp_path / "kv_store_text_chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (tmp_path / "kv_store_llm_response_cache.json").write_text(json.dumps(cache), encoding="utf-8")
    monkeypatch.setattr(extraction_bakeoff, "PILOT", tmp_path)

    picked = [p["document"] for p in extraction_bakeoff._sample(count)]

    assert sum(d.startswith("CPS-SOP") for d in picked) == procedures
    assert sum(d.startswith("CCC-MIN") for d in picked) == minutes
