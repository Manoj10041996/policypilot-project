"""Which versions get local extraction, and in what order: by document family and a chunk limit."""

from app.ingestion.local_plan import extraction_order

CHUNKS = {
    "CCC-MIN-1@v1": 8,
    "CPS-SOP-201@v1": 10,
    "CPS-SOP-202@v1": 4,
    "MEMO-1@v1": 5,
    "OB-1@v1": 3,
    "OB-1@v2": 3,
    "POL-1@v1": 20,
}
KEYS = tuple(CHUNKS)
FAMILIES = ("OB", "MEMO", "POL", "CPS-SOP")


def test_search_only_versions_come_first_and_extraction_follows_family_priority() -> None:
    ordered, chosen = extraction_order(KEYS, CHUNKS, FAMILIES, limit=1000)
    assert ordered[0] == "CCC-MIN-1@v1" and set(ordered) == set(KEYS)
    assert ordered[1:] == (
        "OB-1@v1",
        "OB-1@v2",
        "MEMO-1@v1",
        "POL-1@v1",
        "CPS-SOP-201@v1",
        "CPS-SOP-202@v1",
    )
    assert chosen == frozenset(ordered[1:])


def test_the_chunk_limit_takes_whole_versions_and_keeps_priority() -> None:
    ordered, chosen = extraction_order(KEYS, CHUNKS, FAMILIES, limit=16)
    # OB (6) + MEMO (5) fit; POL (20) does not; CPS-SOP-202 (4) still fits, 201 (10) does not
    assert chosen == frozenset({"OB-1@v1", "OB-1@v2", "MEMO-1@v1", "CPS-SOP-202@v1"})
    assert sum(CHUNKS[k] for k in chosen) <= 16
    assert set(ordered[-len(chosen) :]) == chosen


def test_a_family_name_matches_whole_segments_only() -> None:
    _, chosen = extraction_order(
        ("POLX-1@v1", "POL-1@v1"), {"POLX-1@v1": 1, "POL-1@v1": 1}, ("POL",), limit=10
    )
    assert chosen == frozenset({"POL-1@v1"})


def test_no_family_means_nothing_is_extracted_and_order_is_unchanged() -> None:
    assert extraction_order(KEYS, CHUNKS, (), limit=100) == (KEYS, frozenset())
