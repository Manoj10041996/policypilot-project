"""Pure rules of the Pinecone layout (Task 17): namespaces, ids, metadata, vectors, batches, index
identity. No Pinecone SDK, no network."""

import math
from typing import Any

import pytest

from app.storage import pinecone_layout as layout
from app.storage.pinecone_layout import (
    IndexInfo,
    PineconeIndexMismatchError,
    PineconeLayoutError,
    PineconeMetadataError,
    VectorRecord,
)

# --- namespaces ------------------------------------------------------------------------------


@pytest.mark.parametrize("logical", ["chunks", "entities", "relationships"])
def test_the_three_logical_namespaces_get_distinct_physical_namespaces(logical: str) -> None:
    names = {
        layout.physical_namespace("corpus_a", n) for n in ("chunks", "entities", "relationships")
    }
    assert len(names) == 3
    assert layout.physical_namespace("corpus_a", logical) == f"corpus_a.{logical}"


def test_an_empty_workspace_maps_to_the_default_workspace() -> None:
    assert layout.physical_namespace("", "chunks") == "default.chunks"


def test_different_workspaces_never_share_a_namespace() -> None:
    assert layout.physical_namespace("a", "chunks") != layout.physical_namespace("b", "chunks")


def test_the_separator_cannot_be_forged_by_a_workspace_or_namespace() -> None:
    # "a.b" + "chunks" would collide with "a" + "b.chunks" if dots were allowed in either part.
    with pytest.raises(PineconeLayoutError, match="workspace"):
        layout.physical_namespace("a.b", "chunks")
    with pytest.raises(PineconeLayoutError, match="namespace"):
        layout.physical_namespace("a", "b.chunks")


@pytest.mark.parametrize("workspace", ["has space", "ünïcode", "-leading", "x" * 33, "a/b", "a\n"])
def test_invalid_workspaces_are_rejected_not_sanitised(workspace: str) -> None:
    with pytest.raises(PineconeLayoutError, match="workspace"):
        layout.physical_namespace(workspace, "chunks")


@pytest.mark.parametrize("logical", ["", "Chunks", "1chunks", "a-b", "x" * 33])
def test_invalid_logical_namespaces_are_rejected(logical: str) -> None:
    with pytest.raises(PineconeLayoutError, match="namespace"):
        layout.physical_namespace("ws", logical)


def test_the_longest_valid_namespace_fits_the_pinecone_limit() -> None:
    name = layout.physical_namespace("w" * 32, "n" * 31)
    assert len(name) == layout.MAX_NAMESPACE_LENGTH == 64


@pytest.mark.parametrize(
    "workspace", ["smoke", "smoke12345678", "Smoke12345678", "SMOKE_x", "smoker", "smoke-corpus"]
)
def test_smoke_test_workspace_names_are_reserved_for_the_live_smoke_test(workspace: str) -> None:
    with pytest.raises(PineconeLayoutError, match="reserved"):
        layout.physical_namespace(workspace, "chunks")


def test_reserved_workspaces_work_only_when_explicitly_allowed() -> None:
    allowed = layout.physical_namespace("smoke12345678", "chunks", allow_reserved=True)
    assert allowed == "smoke12345678.chunks"


@pytest.mark.parametrize("workspace", ["corpus", "baseline", "release_1", "snapshot-2026", "smok"])
def test_application_workspace_names_remain_valid(workspace: str) -> None:
    assert layout.physical_namespace(workspace, "entities") == f"{workspace}.entities"


def test_the_reserved_prefix_is_a_single_documented_constant() -> None:
    assert layout.RESERVED_WORKSPACE_PREFIX == "smoke"


# --- record ids ------------------------------------------------------------------------------


@pytest.mark.parametrize("record_id", ["chunk-abc123", "ent-" + "0" * 32, "rel-x", "a" * 512])
def test_valid_record_ids_pass(record_id: str) -> None:
    assert layout.validate_record_id(record_id) == record_id


@pytest.mark.parametrize("record_id", ["", "é", "a" * 513, 5, None, "__pp_barrier__", "__pp_x"])
def test_invalid_or_reserved_record_ids_are_rejected(record_id: Any) -> None:
    with pytest.raises(PineconeLayoutError):
        layout.validate_record_id(record_id)


# --- metadata --------------------------------------------------------------------------------


def make_metadata(source: dict[str, Any], fields: set[str] | None = None) -> dict[str, Any]:
    return layout.build_metadata(
        "chunk-1", source, fields if fields is not None else {"content", "file_path"}, 1_700_000_000
    )


def test_metadata_keeps_only_declared_fields_and_adds_reserved_ones() -> None:
    meta = make_metadata({"content": "text", "file_path": "a.pdf", "ignored": "x"})
    assert meta == {
        "id": "chunk-1",
        "created_at": 1_700_000_000,
        "pp_reserved": False,
        "content": "text",
        "file_path": "a.pdf",
    }


def test_metadata_accepts_pinecone_value_types() -> None:
    meta = make_metadata(
        {"content": "t", "file_path": "p", "n": 3, "f": 2.5, "b": True, "tags": ["a", "b"]},
        {"content", "file_path", "n", "f", "b", "tags"},
    )
    assert meta["n"] == 3 and meta["b"] is True and meta["tags"] == ["a", "b"]


@pytest.mark.parametrize(
    "bad",
    [None, {"nested": 1}, [1, 2], ["a", None], float("nan"), float("inf"), object()],
)
def test_unsupported_metadata_values_are_rejected_not_dropped(bad: Any) -> None:
    with pytest.raises(PineconeMetadataError, match="content"):
        make_metadata({"content": bad, "file_path": "p"})


def test_oversized_metadata_is_rejected_never_truncated() -> None:
    too_big = "x" * (layout.MAX_METADATA_BYTES + 1)
    with pytest.raises(PineconeMetadataError, match="40960|metadata limit"):
        make_metadata({"content": too_big, "file_path": "p"})


def test_metadata_exactly_at_the_limit_is_accepted() -> None:
    overhead = len(layout.metadata_bytes(make_metadata({"content": "", "file_path": "p"})))
    meta = make_metadata(
        {"content": "x" * (layout.MAX_METADATA_BYTES - overhead), "file_path": "p"}
    )
    assert len(layout.metadata_bytes(meta)) == layout.MAX_METADATA_BYTES


def test_a_missing_declared_field_is_simply_absent() -> None:
    meta = make_metadata({"content": "t"})
    assert "file_path" not in meta


def test_reserved_fields_cannot_be_supplied_by_the_caller() -> None:
    meta = make_metadata(
        {"content": "t", "pp_reserved": True, "id": "evil"}, {"content", "id", "pp_reserved"}
    )
    assert meta["pp_reserved"] is False and meta["id"] == "chunk-1"


def test_strip_reserved_removes_only_the_internal_flag() -> None:
    meta = make_metadata({"content": "t"})
    stripped = layout.strip_reserved(meta)
    assert "pp_reserved" not in stripped
    assert stripped["id"] == "chunk-1" and stripped["created_at"] == 1_700_000_000


# --- vectors ---------------------------------------------------------------------------------


def test_a_valid_vector_is_returned_as_floats() -> None:
    assert layout.validate_vector([1, 0.5, 0, 0], 4, label="v") == [1.0, 0.5, 0.0, 0.0]


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        ([1.0, 2.0], "dimension"),
        ([1.0, 2.0, 3.0, 4.0, 5.0], "dimension"),
        ([1.0, math.nan, 0, 0], "finite"),
        ([1.0, math.inf, 0, 0], "finite"),
        ([1.0, "x", 0, 0], "number"),
        ([1.0, True, 0, 0], "number"),
        ([0.0, 0.0, 0.0, 0.0], "zero"),
        ("abcd", "sequence"),
        (None, "sequence"),
    ],
)
def test_malformed_vectors_are_rejected(vector: Any, message: str) -> None:
    with pytest.raises(PineconeLayoutError, match=message):
        layout.validate_vector(vector, 4, label="embedding")


def test_numpy_style_arrays_are_accepted() -> None:
    np = pytest.importorskip("numpy")
    assert layout.validate_vector(np.array([0.0, 1.0, 0.0, 0.0]), 4, label="v") == [
        0.0,
        1.0,
        0.0,
        0.0,
    ]


def test_the_probe_vector_is_a_valid_unit_vector() -> None:
    probe = layout.probe_vector(8)
    assert len(probe) == 8 and layout.validate_vector(probe, 8, label="probe") == probe


# --- batches ---------------------------------------------------------------------------------


def make_records(n: int, dim: int = 4, content: str = "t") -> list[VectorRecord]:
    return [
        VectorRecord(
            id=f"id-{i}",
            values=[1.0] + [0.0] * (dim - 1),
            metadata=make_metadata({"content": content, "file_path": "p"}),
        )
        for i in range(n)
    ]


def test_batches_respect_the_vector_count_limit_and_keep_order() -> None:
    records = make_records(25)
    batches = layout.plan_upsert_batches(records, max_count=10, max_bytes=10_000_000)
    assert [len(b) for b in batches] == [10, 10, 5]
    assert [r.id for b in batches for r in b] == [r.id for r in records]


def test_batches_respect_the_byte_limit() -> None:
    records = make_records(6, content="x" * 1000)
    one = layout.estimate_record_bytes(records[0])
    batches = layout.plan_upsert_batches(records, max_count=100, max_bytes=one * 2 + 1)
    assert [len(b) for b in batches] == [2, 2, 2]


def test_a_single_record_larger_than_the_request_limit_is_rejected() -> None:
    records = make_records(1, content="x" * 5000)
    with pytest.raises(PineconeMetadataError, match="request"):
        layout.plan_upsert_batches(records, max_count=100, max_bytes=1000)


def test_no_records_means_no_batches() -> None:
    assert layout.plan_upsert_batches([], max_count=10, max_bytes=1000) == []


def test_chunking_ids_respects_the_limit() -> None:
    assert layout.chunk_list(list("abcde"), 2) == [["a", "b"], ["c", "d"], ["e"]]
    with pytest.raises(ValueError, match="positive"):
        layout.chunk_list([1], 0)


# --- index identity ----------------------------------------------------------------------------


def good_info(**overrides: Any) -> IndexInfo:
    values: dict[str, Any] = {
        "name": "idx",
        "ready": True,
        "dimension": 8,
        "metric": "cosine",
        "vector_type": "dense",
        "tags": {
            layout.TAG_EMBEDDING_MODEL: "fake-embedding",
            layout.TAG_EMBEDDING_DIMENSION: "8",
        },
    }
    values.update(overrides)
    return IndexInfo(**values)


def test_a_matching_index_is_accepted() -> None:
    layout.check_index(good_info(), model_name="fake-embedding", dimension=8)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ready": False}, "not ready"),
        ({"dimension": 16}, "dimension"),
        ({"dimension": None}, "dimension"),
        ({"metric": "euclidean"}, "metric"),
        ({"vector_type": "sparse"}, "dense"),
        ({"tags": {}}, "tag"),
        (
            {
                "tags": {
                    layout.TAG_EMBEDDING_MODEL: "other-model",
                    layout.TAG_EMBEDDING_DIMENSION: "8",
                }
            },
            "model",
        ),
        (
            {
                "tags": {
                    layout.TAG_EMBEDDING_MODEL: "fake-embedding",
                    layout.TAG_EMBEDDING_DIMENSION: "16",
                }
            },
            "tag",
        ),
        ({"tags": {layout.TAG_EMBEDDING_MODEL: "fake-embedding"}}, "tag"),
    ],
)
def test_a_mismatching_index_is_refused(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(PineconeIndexMismatchError, match=message):
        layout.check_index(good_info(**overrides), model_name="fake-embedding", dimension=8)


def test_dimension_alone_does_not_bind_an_index_to_a_model() -> None:
    info = good_info(tags={layout.TAG_EMBEDDING_DIMENSION: "8"})
    with pytest.raises(PineconeIndexMismatchError, match="tag"):
        layout.check_index(info, model_name="fake-embedding", dimension=8)


def test_an_unnamed_embedding_model_cannot_use_an_index() -> None:
    with pytest.raises(PineconeIndexMismatchError, match="model_name"):
        layout.check_index(good_info(), model_name=None, dimension=8)


def test_mismatch_messages_never_contain_secrets() -> None:
    with pytest.raises(PineconeIndexMismatchError) as caught:
        layout.check_index(good_info(ready=False), model_name="m", dimension=8)
    assert "api" not in str(caught.value).lower()


# --- filters ---------------------------------------------------------------------------------


def test_the_live_filter_excludes_the_barrier_record() -> None:
    assert layout.LIVE_FILTER == {"pp_reserved": {"$eq": False}}


def test_relation_filter_covers_source_and_target() -> None:
    assert layout.relation_filter("Acme") == {
        "$or": [{"src_id": {"$eq": "Acme"}}, {"tgt_id": {"$eq": "Acme"}}]
    }


def test_ids_filter_is_scoped_to_live_records() -> None:
    assert layout.ids_filter(["a", "b"]) == {
        "$and": [layout.LIVE_FILTER, {"id": {"$in": ["a", "b"]}}]
    }


def test_the_barrier_record_is_reserved_and_valid() -> None:
    record = layout.barrier_record(4)
    assert record.id == layout.BARRIER_ID
    assert record.metadata["pp_reserved"] is True
    assert layout.validate_vector(record.values, 4, label="barrier") == record.values
