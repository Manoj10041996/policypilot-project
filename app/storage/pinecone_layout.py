"""Pure rules of the Pinecone layout (Task 17): no SDK, no network.

Physical layout (one explicitly configured dense serverless index per embedding model):

* A Pinecone namespace is ``<workspace>.<logical namespace>`` where the logical namespace is one of
  LightRAG's ``chunks``, ``entities`` and ``relationships``. Neither part may contain ``.``, so two
  different pairs can never produce the same name. Invalid names are rejected, never sanitised.
* Record ids are LightRAG's own ids (``chunk-<md5>``, ``ent-<md5>``, ``rel-<md5>``): ASCII, at most
  512 bytes, never prefixed ``__pp_`` (reserved for this adapter's barrier record).
* Every real record carries ``id``, ``created_at`` and ``pp_reserved=False`` next to the metadata
  fields LightRAG declares. The barrier record has ``pp_reserved=True``; every read filters on
  ``pp_reserved == False`` so it is never returned, counted or deleted by a data operation.
* An index is bound to its embedding model by two index tags (``TAG_EMBEDDING_MODEL`` and
  ``TAG_EMBEDDING_DIMENSION``): the dimension alone cannot tell two models apart.
"""

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

DEFAULT_WORKSPACE: Final = "default"
# Workspace names starting with this prefix (any case) belong to the live smoke test and are refused
# for application data unless a caller explicitly allows them (only the smoke test does).
RESERVED_WORKSPACE_PREFIX: Final = "smoke"
NAMESPACE_SEPARATOR: Final = "."
MAX_NAMESPACE_LENGTH: Final = 64
_WORKSPACE_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
_LOGICAL_PATTERN: Final = re.compile(r"[a-z][a-z0-9_]{0,30}")

MAX_RECORD_ID_BYTES: Final = 512
RESERVED_ID_PREFIX: Final = "__pp_"
BARRIER_ID: Final = "__pp_barrier__"

ID_FIELD: Final = "id"
CREATED_AT_FIELD: Final = "created_at"
RESERVED_FLAG: Final = "pp_reserved"
MAX_METADATA_BYTES: Final = 40_960

# Pinecone limits, kept conservative: a request is capped on count and encoded size.
MAX_UPSERT_VECTORS: Final = 100
MAX_UPSERT_REQUEST_BYTES: Final = 1_500_000
MAX_ID_BATCH: Final = 1_000
MAX_TOP_K: Final = 1_000

TAG_EMBEDDING_MODEL: Final = "policypilot_embedding_model"
TAG_EMBEDDING_DIMENSION: Final = "policypilot_embedding_dim"
REQUIRED_METRIC: Final = "cosine"
REQUIRED_VECTOR_TYPE: Final = "dense"

LIVE_FILTER: Final[dict[str, Any]] = {RESERVED_FLAG: {"$eq": False}}


class PineconeLayoutError(ValueError):
    """An input the Pinecone layout cannot represent. Messages never carry credentials."""


class PineconeMetadataError(PineconeLayoutError):
    """Metadata or a request that exceeds Pinecone's limits; nothing is truncated."""


class PineconeIndexMismatchError(RuntimeError):
    """The configured index does not match the embedding model or the required settings."""


@dataclass(frozen=True)
class VectorRecord:
    """One vector as it is sent to Pinecone."""

    id: str
    values: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class IndexInfo:
    """What Pinecone reports about an index (the parts the adapter checks)."""

    name: str
    ready: bool
    dimension: int | None
    metric: str | None
    vector_type: str | None
    tags: Mapping[str, str] = field(default_factory=dict)


# --- namespaces ------------------------------------------------------------------------------


def physical_namespace(
    workspace: str, logical_namespace: str, *, allow_reserved: bool = False
) -> str:
    """Return the Pinecone namespace for a workspace and a LightRAG logical namespace.

    Workspaces starting with ``RESERVED_WORKSPACE_PREFIX`` are reserved for the live smoke test and
    are refused unless ``allow_reserved`` is set, so application data can never share a name with
    (or be mistaken for) a smoke-test namespace.
    """
    effective = workspace or DEFAULT_WORKSPACE
    if not isinstance(effective, str) or not _WORKSPACE_PATTERN.fullmatch(effective):
        raise PineconeLayoutError(
            "workspace must be 1-32 characters of letters, digits, '_' or '-', starting with a "
            "letter or digit (no '.')"
        )
    if not allow_reserved and effective.lower().startswith(RESERVED_WORKSPACE_PREFIX):
        raise PineconeLayoutError(
            f"workspace names starting with {RESERVED_WORKSPACE_PREFIX!r} are reserved for the "
            "live smoke test"
        )
    if not isinstance(logical_namespace, str) or not _LOGICAL_PATTERN.fullmatch(logical_namespace):
        raise PineconeLayoutError(
            "namespace must be 1-31 lowercase letters, digits or '_', starting with a letter"
        )
    return f"{effective}{NAMESPACE_SEPARATOR}{logical_namespace}"


# --- ids and metadata ------------------------------------------------------------------------


def validate_record_id(record_id: Any) -> str:
    if not isinstance(record_id, str) or not record_id:
        raise PineconeLayoutError("record id must be a non-empty string")
    if not record_id.isascii():
        raise PineconeLayoutError("record id must be ASCII")
    if len(record_id.encode("ascii")) > MAX_RECORD_ID_BYTES:
        raise PineconeLayoutError(f"record id exceeds {MAX_RECORD_ID_BYTES} bytes")
    if record_id.startswith(RESERVED_ID_PREFIX):
        raise PineconeLayoutError(f"record ids starting with {RESERVED_ID_PREFIX!r} are reserved")
    return record_id


def _check_metadata_value(name: str, value: Any) -> None:
    if isinstance(value, bool | str):
        return
    if isinstance(value, int | float):
        if isinstance(value, float) and not math.isfinite(value):
            raise PineconeMetadataError(f"metadata field {name!r} must be a finite number")
        return
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return
    raise PineconeMetadataError(
        f"metadata field {name!r} has an unsupported value ({type(value).__name__}); Pinecone "
        "accepts strings, finite numbers, booleans and lists of strings"
    )


def metadata_bytes(metadata: Mapping[str, Any]) -> bytes:
    return json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def build_metadata(
    record_id: str, source: Mapping[str, Any], meta_fields: set[str], created_at: int
) -> dict[str, Any]:
    """Build the stored metadata: declared and reserved fields, validated and never truncated."""
    metadata: dict[str, Any] = {}
    for name in sorted(meta_fields):
        if name in (ID_FIELD, CREATED_AT_FIELD, RESERVED_FLAG) or name not in source:
            continue
        _check_metadata_value(name, source[name])
        metadata[name] = source[name]
    metadata[ID_FIELD] = record_id
    metadata[CREATED_AT_FIELD] = created_at
    metadata[RESERVED_FLAG] = False
    size = len(metadata_bytes(metadata))
    if size > MAX_METADATA_BYTES:
        raise PineconeMetadataError(
            f"metadata for record {record_id!r} is {size} bytes; the metadata limit is "
            f"{MAX_METADATA_BYTES} bytes and nothing is truncated"
        )
    return metadata


def strip_reserved(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Metadata as LightRAG sees it: without the adapter's internal flag."""
    return {key: value for key, value in metadata.items() if key != RESERVED_FLAG}


# --- vectors ---------------------------------------------------------------------------------


def validate_vector(values: Any, dimension: int, *, label: str) -> list[float]:
    """Return ``values`` as floats; reject wrong size, non-finite, non-numeric or zero vectors."""
    if isinstance(values, str | bytes) or values is None:
        raise PineconeLayoutError(f"{label} must be a sequence of numbers")
    try:
        items = list(values)
    except TypeError:
        raise PineconeLayoutError(f"{label} must be a sequence of numbers") from None
    if len(items) != dimension:
        raise PineconeLayoutError(
            f"{label} has dimension {len(items)}; the embedding function produces {dimension}"
        )
    floats: list[float] = []
    for item in items:
        if isinstance(item, bool):
            raise PineconeLayoutError(f"{label} contains a non-number element")
        try:
            number = float(item)
        except (TypeError, ValueError):
            raise PineconeLayoutError(f"{label} contains a non-number element") from None
        if not math.isfinite(number):
            raise PineconeLayoutError(f"{label} contains a non-finite value")
        floats.append(number)
    if not any(floats):
        raise PineconeLayoutError(f"{label} is a zero vector, which cosine similarity cannot use")
    return floats


def probe_vector(dimension: int) -> list[float]:
    """A fixed unit vector used for existence and freshness probes (never a real embedding)."""
    return [1.0] + [0.0] * (dimension - 1)


def barrier_record(dimension: int) -> VectorRecord:
    """The reserved record whose write LSN orders every earlier write, including deletes."""
    return VectorRecord(
        id=BARRIER_ID,
        values=probe_vector(dimension),
        metadata={ID_FIELD: BARRIER_ID, RESERVED_FLAG: True},
    )


# --- batches ---------------------------------------------------------------------------------


def estimate_record_bytes(record: VectorRecord) -> int:
    """Upper-ish estimate of a record's encoded size (floats take at most ~12 characters)."""
    return len(record.id) + 12 * len(record.values) + len(metadata_bytes(record.metadata)) + 32


def plan_upsert_batches(
    records: Sequence[VectorRecord], *, max_count: int, max_bytes: int
) -> list[list[VectorRecord]]:
    """Split records into requests within the count and size limits, keeping their order."""
    batches: list[list[VectorRecord]] = []
    current: list[VectorRecord] = []
    current_bytes = 0
    for record in records:
        size = estimate_record_bytes(record)
        if size > max_bytes:
            raise PineconeMetadataError(
                f"record {record.id!r} needs about {size} bytes, more than the {max_bytes}-byte "
                "request limit; nothing is truncated"
            )
        if current and (len(current) >= max_count or current_bytes + size > max_bytes):
            batches.append(current)
            current, current_bytes = [], 0
        current.append(record)
        current_bytes += size
    if current:
        batches.append(current)
    return batches


def chunk_list[T](items: Sequence[T], size: int) -> list[list[T]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    return [list(items[start : start + size]) for start in range(0, len(items), size)]


# --- index identity --------------------------------------------------------------------------


def check_index(info: IndexInfo, *, model_name: str | None, dimension: int) -> None:
    """Refuse an index that is not ready, dense, cosine, the right size and bound to the model."""
    if not model_name:
        raise PineconeIndexMismatchError(
            "embedding_func.model_name is required: an index is bound to an embedding model, "
            "and the dimension alone cannot tell two models apart"
        )
    if not info.ready:
        raise PineconeIndexMismatchError(f"index {info.name!r} is not ready")
    if info.vector_type != REQUIRED_VECTOR_TYPE:
        raise PineconeIndexMismatchError(
            f"index {info.name!r} must be a dense index (it reports {info.vector_type!r})"
        )
    if info.metric != REQUIRED_METRIC:
        raise PineconeIndexMismatchError(
            f"index {info.name!r} uses metric {info.metric!r}; cosine is required"
        )
    if info.dimension != dimension:
        raise PineconeIndexMismatchError(
            f"index {info.name!r} has dimension {info.dimension}; the embedding function "
            f"produces {dimension}"
        )
    tagged_model = info.tags.get(TAG_EMBEDDING_MODEL)
    tagged_dimension = info.tags.get(TAG_EMBEDDING_DIMENSION)
    if tagged_model is None or tagged_dimension is None:
        raise PineconeIndexMismatchError(
            f"index {info.name!r} is not bound to an embedding model: set the index tags "
            f"{TAG_EMBEDDING_MODEL!r} and {TAG_EMBEDDING_DIMENSION!r}"
        )
    if tagged_dimension != str(dimension):
        raise PineconeIndexMismatchError(
            f"index {info.name!r} tag {TAG_EMBEDDING_DIMENSION!r} is {tagged_dimension!r}, "
            f"expected {dimension}"
        )
    if tagged_model != model_name:
        raise PineconeIndexMismatchError(
            f"index {info.name!r} is bound to embedding model {tagged_model!r}, not {model_name!r}"
        )


# --- filters ---------------------------------------------------------------------------------


def relation_filter(entity_name: str) -> dict[str, Any]:
    """Selects every relation whose source or target is ``entity_name``."""
    return {"$or": [{"src_id": {"$eq": entity_name}}, {"tgt_id": {"$eq": entity_name}}]}


def ids_filter(ids: Sequence[str]) -> dict[str, Any]:
    """Selects live records whose ``id`` metadata is one of ``ids``."""
    return {"$and": [LIVE_FILTER, {ID_FIELD: {"$in": list(ids)}}]}
