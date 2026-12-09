# Pinecone adapter contract (Task 16)

Status: **contract skeleton only.** `app/storage/pinecone_vector.py` is not an operational Pinecone
backend and must not be enabled for production indexing or retrieval. It opens no connection,
imports no Pinecone SDK and makes no network call. Every data operation raises
`PineconeAdapterNotImplementedError`; only `initialize` and `finalize` are deliberate no-ops so
that LightRAG can be constructed and its lifecycle exercised offline.

Pinned: `lightrag-hku==1.5.8` (the latest stable release on 2026-12-09; 1.5.9rc1 is a
pre-release and is not used). Verified against the installed source with `inspect`, not only the
wheel that was read before installation.

## 1. How LightRAG finds a storage class

1. `LightRAG.__post_init__` loops over the configured backends. For each it calls
   `lightrag.kg.verify_storage_implementation(type, name)`: the name must be in
   `STORAGE_IMPLEMENTATIONS[type]["implementations"]`, else `ValueError`.
2. It then calls `lightrag.utils.check_storage_env_vars(name)`: every variable listed in
   `STORAGE_ENV_REQUIREMENTS[name]` must exist in `os.environ`, else `ValueError` naming the
   variable. **It tests existence only: an empty value passes.** The adapter therefore also
   rejects an empty or blank `PINECONE_API_KEY` itself (`PineconeConfigurationError`).
3. `lightrag.kg.factory.get_storage_class(name)` returns the class. Four default backends are
   imported directly; any other name goes through `STORAGES[name]` and
   `importlib.import_module(path, package="lightrag")`, then `getattr(module, name)`. An absolute
   module path (`app.storage.pinecone_vector`) is not affected by `package`.
4. LightRAG builds three vector stores with `namespace`, `workspace`, `global_config`,
   `embedding_func` and `meta_fields`:

| Store | `namespace` | `meta_fields` |
|:--|:--|:--|
| chunks | `chunks` | `full_doc_id`, `content`, `file_path` |
| entities | `entities` | `entity_name`, `source_id`, `content`, `file_path` |
| relationships | `relationships` | `src_id`, `tgt_id`, `source_id`, `content`, `file_path` |

## 2. The three registries, edited in place

`register_pinecone_adapter()` is the only code that touches LightRAG's private registries.

| Registry (`lightrag.kg`) | Shape | Our entry |
|:--|:--|:--|
| `STORAGES` | `dict[str, str]` name → module path | `"PineconeVectorDBStorage": "app.storage.pinecone_vector"` |
| `STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]` | `list[str]` of allowed names (next to `required_methods: ["query", "upsert"]`) | `"PineconeVectorDBStorage"` appended |
| `STORAGE_ENV_REQUIREMENTS` | `dict[str, list[str]]` name → required variables | `"PineconeVectorDBStorage": ["PINECONE_API_KEY"]` |

Behaviour (all tested): dictionary and list **identities are preserved** (never reassigned, so
`lightrag.kg.factory`, which did `from lightrag.kg import STORAGES`, sees the change);
registration is **idempotent**; a **conflicting** existing entry (a different module path, or
different required variables) is refused and nothing changes; everything is validated before the
first write and any later failure, including the loader check, **rolls back** only the writes this
call made; unexpected library structures raise `PineconeRegistrationError` instead of an
`AttributeError`. Importing the module registers nothing. The caller must call
`register_pinecone_adapter()` (and, for a key held in `Settings`/`.env`,
`prepare_pinecone_environment(settings)`) before constructing `LightRAG`.

## 3. Exact `BaseVectorStorage` contract (1.5.8)

Constructor (dataclass, in order): `namespace: str`, `workspace: str`, `global_config: dict`,
`embedding_func: EmbeddingFunc | None`, `cosine_better_than_threshold: float = 0.2`,
`meta_fields: set[str]` (default empty set). Class variable `requires_embedding_func = True`;
subclasses call `self._validate_embedding_func()` first in `__post_init__`.

Abstract methods (all `async`; the adapter implements each with the same signature):

| Method | Signature | Skeleton |
|:--|:--|:--|
| `index_done_callback` | `() -> None` | raises |
| `drop` | `() -> dict[str, str]` | raises |
| `query` | `(query: str, top_k: int, query_embedding: list[float] = None) -> list[dict]` | raises |
| `upsert` | `(data: dict[str, dict[str, Any]]) -> None` | raises |
| `delete_entity` | `(entity_name: str) -> None` | raises |
| `delete_entity_relation` | `(entity_name: str) -> None` | raises |
| `get_by_id` | `(id: str) -> dict \| None` | raises |
| `get_by_ids` | `(ids: list[str]) -> list[dict]` | raises |
| `delete` | `(ids: list[str])` | raises |
| `get_vectors_by_ids` | `(ids: list[str]) -> dict[str, list[float]]` | raises |

Optional, non-abstract methods:

| Method | 1.5.8 default | Skeleton |
|:--|:--|:--|
| `initialize()`, `finalize()` | no-op | no-op (contract verification only) |
| `get_exact_count()`, `is_empty()` | raise `StorageCapabilityError` | raise our error |
| `get_by_ids_strict(ids)` | built on `get_by_ids` | raises our error |
| `drop_pending_index_ops()`, `drop_pending_upserts(*, cache_types=None)` | return `None` | inherited |
| `has_pending_index_ops(*, include_deletes=False)` | `False` | inherited |
| `vector_space_adoption_pending()`, `adopt_vector_space()` | `False` | inherited |
| `model_container_name(model_name, embedding_dim)` | `None` | inherited |
| `unvouched_sibling_containers()`, `drop_sibling_models(vouched=())`, `drop_all_models(vouched=())` | model-isolation helpers | inherited |

The real adapter must decide each inherited hook deliberately (model isolation and pending-index
semantics matter for version isolation and deletion consistency).

## 4. Not supported by the skeleton

Everything that touches data or Pinecone: upsert, query, get, delete, drop, counts, emptiness,
the flush callback, namespaces/indexes in Pinecone, dimension and score handling, restart
recovery, deletion consistency and version isolation. No in-memory fake exists on purpose: a fake
could be mistaken for a real backend. No Pinecone SDK is installed.

## 5. Private-API risks

- `STORAGES`, `STORAGE_IMPLEMENTATIONS` and `STORAGE_ENV_REQUIREMENTS` are not documented public
  API. Other releases may rename, restructure or validate them differently.
- `STORAGE_IMPLEMENTATIONS[...]["required_methods"]` lists only `query` and `upsert`; the real
  abstract set is larger, so the registry gives no protection against an incomplete class. A test
  pins the exact abstract set and signatures.
- `lightrag.kg.factory` binds `STORAGES` at import; only in-place edits work. A release that
  copies the dict or resolves classes differently would break registration; the loader check at
  registration time detects this.
- `check_storage_env_vars` accepts empty variables (see section 1) and reads `os.environ`, not
  `Settings`; hence `prepare_pinecone_environment`, which exports the key without printing it and
  never overwrites a non-empty existing variable.
- `LightRAG` defaults to `TiktokenTokenizer()`, which downloads its vocabulary on first use. Real
  runs must supply a tokenizer or allow that download deliberately; tests use a stub.
- Several LightRAG backend and LLM modules (for example `kg/neo4j_impl.py`) use `pipmaster` to
  install missing packages at import time. The Pinecone skeleton imports none of them. For the
  later Neo4j task, confirm `neo4j` is already installed so no runtime installation happens.
- Base-class members change between releases (the model-isolation and pending-index hooks above
  are recent). Dataclass field order is part of the contract.

## 6. Dependency footprint

`uv add "lightrag-hku==1.5.8"` (no extras, no pre-releases, no Pinecone SDK) added LightRAG plus
41 packages and about 1,290 lines to `uv.lock`: `aiohttp`, `google-genai`, `google-api-core`,
`google-auth`, `httpx`, `json-repair`, `nano-vectordb`, `networkx`, `numpy` 2.5.5, `pandas` 3.1.2,
`pipmaster`, `protobuf`, `pypinyin`, `requests`, `setuptools`, `tenacity`, `tiktoken`, `websockets`
and their transitive dependencies. LightRAG declares them as base requirements, so they cannot
be avoided with this release. mypy treats `lightrag` as untyped (`ignore_missing_imports` override
in `pyproject.toml`; the adapter's base-class line carries one `type: ignore[misc]`).

## 7. Upgrade checklist (any change of the LightRAG pin)

1. Read the release notes; confirm the new version is stable, not a pre-release.
2. `uv add "lightrag-hku==<new>"`, then re-run `uv run pytest tests/unit/test_pinecone_registration.py`.
   The abstract-set and signature test fails first if the interface changed.
3. Re-inspect `lightrag/kg/__init__.py` (the three registries), `lightrag/kg/factory.py` (loader),
   `LightRAG.__post_init__` (verification and construction order) and `lightrag/base.py`
   (`BaseVectorStorage`, `StorageNameSpace`).
4. Re-check the optional hooks in section 3 and decide each one for the real adapter.
5. Re-check `check_storage_env_vars` behaviour for empty values and the default tokenizer.
6. Update this document and `docs/DEVELOPMENT_STATUS.md`.

## 8. Verification (offline)

`tests/unit/test_pinecone_registration.py` uses dummy credentials, fake embedding and LLM
functions that fail if called, a stub tokenizer, temporary working directories and the offline
network guard (asyncio's Windows self-pipe is allowed only during event-loop creation and only
for loopback; a test proves everything else stays blocked). It snapshots the three registries and
`PINECONE_API_KEY` before each test and restores them afterwards, so tests do not depend on each
other; the file also passes in reverse order. Constructing a real `LightRAG` yields three
adapter instances with namespaces `chunks`, `entities` and `relationships`;
`initialize_storages()` and `finalize_storages()` complete without any network access.
