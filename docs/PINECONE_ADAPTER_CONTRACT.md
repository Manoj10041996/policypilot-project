# Pinecone adapter contract (Tasks 16–17)

Status: **implemented; verified offline against an in-memory fake and by the seven live smoke tests
on the permanent `policypilot` index (section 14); commit pending approval.** Task 16 delivered the
registration mechanism and a non-operational skeleton; Task 17 replaces the skeleton with the real
adapter. The private delete-LSN diagnostic is deferred (section 14).

Pinned: `lightrag-hku==1.5.8` (stable) and `pinecone==10.3.0` (no extras). Verified against the
installed LightRAG source with `inspect` and against the installed Pinecone SDK source.

## 1. Modules

| Module | Role |
|:--|:--|
| `app/storage/pinecone_layout.py` | Pure rules: namespaces, ids, metadata, vectors, batches, filters, index identity. No SDK, no network. |
| `app/storage/pinecone_index.py` | `PineconeIndexClient` interface and `SdkPineconeIndexClient` (official asyncio SDK). Maps SDK errors to transient or permanent. The only module that imports the SDK, and only inside functions. |
| `app/storage/pinecone_vector.py` | `PineconeVectorDBStorage` (the LightRAG adapter) and the Task 16 registration helpers. Never imports the SDK. |

## 2. How LightRAG finds a storage class (Task 16, unchanged)

1. `LightRAG.__post_init__` calls `lightrag.kg.verify_storage_implementation(type, name)`: the name
   must be in `STORAGE_IMPLEMENTATIONS[type]["implementations"]`.
2. It calls `lightrag.utils.check_storage_env_vars(name)`: every variable in
   `STORAGE_ENV_REQUIREMENTS[name]` must exist in `os.environ`. **It tests existence only; an empty
   value passes**, so the adapter also rejects an empty or blank `PINECONE_API_KEY`.
3. `lightrag.kg.factory.get_storage_class(name)` imports `STORAGES[name]` (absolute module paths
   work) and returns the class. LightRAG then builds three stores with `namespace`, `workspace`,
   `global_config`, `embedding_func` and `meta_fields`.

`register_pinecone_adapter()` is the only code that edits the three private registries, in place:
identities are preserved, a conflicting existing entry is refused, everything is validated first and
a later failure (including the loader check) rolls back only its own writes. Importing the module
registers nothing; call it, and `prepare_pinecone_environment(settings)` for a key held in
`Settings`/`.env`, before constructing `LightRAG`.

## 3. Physical layout and embedding-model identity

* **One existing dense, cosine, serverless index per embedding-model identity and dimension.** The
  adapter requires `PINECONE_INDEX_NAME` and **never creates, recreates or deletes an index**; the
  `PineconeIndexClient` interface has no such operation.
* **Validation at `initialize()`:** the index is ready, `vector_type == dense`, `metric == cosine`,
  `dimension == embedding_func.embedding_dim`, and it carries both index tags below. A mismatch
  raises `PineconeIndexMismatchError` and the client is closed.
* **Model identity is bound by index tags**, because a dimension alone cannot tell two models apart
  (different models can share a dimension):

  | Tag | Value |
  |:--|:--|
  | `policypilot_embedding_model` | exactly `embedding_func.model_name` |
  | `policypilot_embedding_dim` | the dimension as a string |

  `embedding_func.model_name` is therefore mandatory. Tags are set when the index is created or
  later with the SDK (`pc.indexes.configure(name, tags={...})`); changing the embedding model means
  a different index (or an explicit, approved re-tag after re-embedding everything).
* `PINECONE_CLOUD` and `PINECONE_REGION` (validated `Settings` fields) document where an approved
  index lives; they are for provisioning only and are not read at runtime.
* **One permanent index, `policypilot`** (the account allows one): dense, cosine, serverless AWS
  `us-east-1`, on-demand read capacity, deletion protection on, no integrated embedding. **Final
  configuration** (created 2026-12-09 with the pinned SDK's legacy dense path, which declares the
  reserved `_values` field of a classic Vectors API index, never a document-schema index; the model is
  the user's engineering selection after the evaluation described in
  `docs/EMBEDDING_MODEL_EVALUATION_PLAN.md`): embedding model `text-embedding-3-large` at **1024**
  dimensions, requested directly from OpenAI with `dimensions=1024` (not truncated locally). The
  dimension is fixed when the index is created; the model identity is only the tag, which can be
  edited, but changing the model means re-embedding every application namespace. 1024 was chosen
  because it keeps both OpenAI candidates (and other 1024-dimension models) usable without a new
  index. The smoke test and the application share the index and are separated only by namespaces
  (section 4).

## 4. Namespaces and workspace isolation

A Pinecone namespace is `<workspace>.<namespace>` where `<namespace>` is LightRAG's `chunks`,
`entities` or `relationships`. Workspace: 1–32 characters of `[A-Za-z0-9_-]` starting with a letter
or digit (empty maps to `default`); namespace: 1–31 of `[a-z0-9_]` starting with a letter. Neither
may contain `.`, so two different pairs can never produce the same name (maximum length 64).
Invalid names raise `PineconeLayoutError`; nothing is sanitised.

**Reserved names:** workspaces starting with `smoke` (any case) are reserved for the live smoke test
and are refused by `physical_namespace` and therefore by the adapter. Only a class-level switch,
`PineconeVectorDBStorage.allow_smoke_workspaces` (default `False`), lifts it; application code never
sets it (a test scans `app/` to keep it that way) and only the smoke session enables it, for the
duration of the run.

**Workspace isolation separates independently configured corpora or snapshots. It does not replace
document-version eligibility.** The adapter preserves the metadata LightRAG declares in
`meta_fields` (for example `full_doc_id`, `file_path`, `source_id`) so the lifecycle and retrieval
layers can filter and cite by `(doc_id, version)`; it never deletes historical, superseded or
retired evidence on its own, and corpora are not duplicated per release.

## 5. Records and metadata

* Record ids are LightRAG's own (`chunk-<md5>`, `ent-<md5>`, `rel-<md5>`): ASCII, at most 512 bytes,
  never starting with `__pp_` (reserved). Invalid ids are rejected on write; on read they are simply
  absent.
* Stored metadata = the declared `meta_fields` present in the item + `id`, `created_at` (unix
  seconds) and the internal flag `pp_reserved=False`. Values must be strings, finite numbers,
  booleans or lists of strings; `None`, nested objects or non-finite numbers are rejected. Metadata
  over 40,960 bytes is **rejected, never truncated**. `content` is stored in metadata because
  LightRAG's results include it.
* Results are `{**metadata (without pp_reserved), "distance": score, "created_at": ...}`.
* **Barrier record:** `__pp_barrier__` (`pp_reserved=True`), written only after deletes (§8). Every
  read filters on `pp_reserved == False`, so it is never returned, fetched, counted by `is_empty`
  or matched by a data operation.

## 6. Dimensions and scores

* The expected dimension comes from the embedding function. Every document vector, query vector and
  the index itself are checked; wrong length, non-finite values, non-numbers and zero vectors
  (undefined under cosine) raise.
* Scores are Pinecone's cosine similarity (higher is better), returned as `distance` like LightRAG's
  other backends. `cosine_better_than_threshold` comes from
  `global_config["vector_db_storage_cls_kwargs"]` (required, within [-1, 1]) and is **inclusive**
  (`score >= threshold`, matching the FAISS and Qdrant adapters); boundary tests cover the exact
  value and one floating-point step either side. `top_k` is applied before the threshold, as in the
  other backends. A precomputed `query_embedding` is used as supplied (validated), never recomputed.
* Limits respected: at most 100 vectors and about 1.5 MB per upsert request (records are split;
  one record that cannot fit alone is rejected), 1,000 ids per fetch/delete request, `top_k` ≤ 1,000.

## 7. Storage lifecycle and the buffer

| Operation | Behaviour |
|:--|:--|
| `upsert`, `delete`, `delete_entity` | Buffered. Metadata is validated first; one bad item rejects the whole call. The last operation per id wins (upsert-then-delete ends deleted, delete-then-upsert ends present). `delete_entity` uses `compute_mdhash_id(name, prefix="ent-")`, LightRAG's exact derivation. |
| `get_by_id`, `get_by_ids`, `get_by_ids_strict`, `get_vectors_by_ids` | Read-your-writes: the buffer is consulted first (a buffered delete reads as absent). Transport errors **raise** (never read as a miss). `get_by_ids` returns found records; the strict variant is aligned with `ids` with `None` for absent ids. |
| `query` | Server-side only: sees flushed data, not the buffer (as in the other backends). |
| `index_done_callback` | Flush under a lock: embed what is missing (cached on the operation, so a retry never re-embeds), delete in batches, upsert in bounded batches, **confirm** (§8), then clear the buffer. Any failure raises `PineconeFlushError` (a `ReferencesIntactFlushError`) and leaves every operation buffered; the retry is idempotent. |
| `delete_entity_relation` | Immediate server-side delete by metadata filter on `src_id` **or** `tgt_id`, confirmed for all matches (§8); matching buffered upserts are pruned only after success so they cannot be recreated; on failure the buffer is untouched. |
| `drop` | Empties **only this namespace** (`delete_all` on its own namespace; never the index, another workspace or another namespace), confirms, then clears the buffer. Failure is returned as `{"status": "error", ...}`, never as success. |
| `drop_pending_index_ops` | Discards the whole buffer (the pipeline abort path). |
| `drop_pending_upserts(cache_types=None)` | Discards buffered upserts and keeps buffered deletes; returns the count. With `cache_types` it returns `0` (vector rows are never LLM-cache rows, so nothing qualifies). |
| `has_pending_index_ops(include_deletes=False)` | Upserts only by default. |
| `is_empty` | `True` only after a successful read found no live record; buffered upserts count as content; errors raise. |
| `get_exact_count` | Raises `StorageCapabilityError`: Pinecone statistics are eventually consistent, so an exact count is not possible. |
| `initialize` / `finalize` | `initialize` opens and validates; idempotent. `finalize` flushes, closes the client even if the flush failed, and re-raises the flush error (pending operations are not silently dropped). |

Concurrency and robustness: one `asyncio.Lock` protects the buffer and every flush or destructive
operation (writers wait while a flush runs, and nothing they add is lost). Every request has a
timeout (`POLICYPILOT_REQUEST_TIMEOUT_SECONDS`) and bounded retries (`POLICYPILOT_MAX_RETRIES`,
exponential backoff capped at 8 s) for transient failures only (timeouts, connection errors, 429,
5xx); permanent errors fail at once. Cancellation propagates, the lock is released and the buffer is
intact. Errors carry the exception type and HTTP status only, never headers, bodies, credentials or
record content, and logs carry counts, not content.

## 8. Deletion consistency (the LSN investigation)

Pinecone reads are eventually consistent. Findings for SDK 10.3.0:

* `upsert` responses expose `response_info.lsn_committed` (log position of the write).
* `query` responses expose `response_info.lsn_reconciled` (how far the index has caught up);
  `ResponseInfo.is_reconciled(target)` is the documented read-your-writes check. `fetch` responses
  carry no reconciled position, and fetch and search can see a write at different times, so **a
  single absent fetch proves nothing about query consistency** and is never used as proof.
* **The SDK's `delete()` returns `None`.** Pinecone's data-freshness guide says the write LSN header
  (`x-pinecone-request-lsn`) applies to deletes as well ("use the same method to get the LSN for an
  update or delete request"), so the limit is the SDK's, not the API's: `Index.delete` calls its
  internal HTTP client, which does return the `httpx.Response` with its headers, and discards it,
  whereas `upsert`/`query` pass the response through `extract_response_info`. The SDK offers no
  public hook (no response hooks, no raw-response option) and `ResponseInfo`'s own docstring even
  mentions delete responses while `delete()` cannot return one. The only ways to read the delete LSN
  are the private `index._http.post("/vectors/delete", ...)` or a raw REST call; neither is a
  supported SDK interface. (The Pinecone REST reference page for delete does not list response
  headers, so the delete header rests on the guide's statement and is observed by a diagnostic in the
  live smoke test.) The adapter therefore orders its confirmation with a barrier write, using public
  SDK calls only; the production adapter has no private-SDK dependency (a test scans `app/` for
  `_http` and private index attributes). If the live diagnostic shows the header is present on deletes, a hybrid that reads
  it through a pinned private path (falling back to the barrier) is possible, at the cost of a
  private-API dependency; that is a design decision, not made here.

Strategy (works for deletes by id, by filter and `delete_all`, for every matching record; the LSN is
per namespace, which is why the barrier is written in the same namespace as the deletes):

1. After the deletes, write the reserved barrier record. Its `lsn_committed` is later than every
   earlier write, including the deletes (the log is ordered).
2. Poll a query until its `lsn_reconciled >= barrier LSN` (bounded by `confirm_timeout_seconds`,
   30 s). Upsert-only flushes wait on the largest upsert LSN instead; no barrier is written.
3. Prove the deletion with an existence query using the same selector (`top_k=1`: one remaining
   match is enough to fail, so it is not a sample): `id in [...]` for deleted ids, the relation
   filter for `delete_entity_relation`, the live filter for `drop`.
4. A server that reports no LSN, an index that does not catch up in time, or a deletion that does not
   take effect raises `PineconeConsistencyError` and leaves the operations buffered. Nothing is
   reported as done.

**How every operation treats the barrier** (each row is a test in `test_pinecone_vector.py`):

| Operation | Handling |
|:--|:--|
| Written | Only when a flush (or `delete_entity_relation`, or `drop`) deleted something; last, in the same namespace, after the deletes (history asserted: delete LSN < upsert LSN < barrier LSN, nothing in other namespaces). |
| `query` | Server-side filter `pp_reserved == False`, plus a client-side drop of any reserved match. |
| `get_by_id`, `get_by_ids`, `get_by_ids_strict`, `get_vectors_by_ids` | The reserved id is "not representable" and reads as absent without a request; a direct fetch also discards reserved records. |
| `is_empty` | Live-filtered probe: a namespace holding only the barrier reads as empty. |
| `get_exact_count` | Not offered (`StorageCapabilityError`). |
| `delete`, `delete_entity` | Ids starting `__pp_` are rejected, so the barrier cannot be deleted by name. |
| `delete_entity_relation` | Filter on `src_id`/`tgt_id`; the barrier has neither, so it is never matched. |
| `drop` | `delete_all` removes it, then it is rewritten to order the confirmation; the namespace still reads as empty. |
| Confirmation queries | All scoped by the live filter. |

**Assumptions the live smoke test had to confirm (offline tests use a fake that implements them;
the live outcome is in section 14):**
(a) a dense serverless index returns the LSN headers on upsert and query (and, as a diagnostic for
the design question above, on delete); (b) delete by metadata
filter is supported; (c) `pp_reserved == False` filtering behaves as modelled; (d) the barrier's
LSN orders after the deletes; (e) deleting from a namespace that does not exist is a 404 that the
wrapper treats as "nothing to delete"; (f) `IndexModel` exposes `dimension`, `metric`,
`vector_type` and `tags`; (g) a metadata-filtered existence query (`top_k=1`) finds records when they
exist (the live relation test counts the matches before the delete, expects zero after). If (a) or (b) fails, work stops for design approval.

## 9. Restart, shutdown and crashes

* **Flushed data survives** client and process restarts (it is in Pinecone).
* **Graceful shutdown** (`finalize`) flushes, closes the client and raises if the flush failed.
* **A crash loses the in-memory buffer.** The adapter does not claim otherwise and adds no journal or
  extra store. What LightRAG 1.5.8 does about it (read in `lightrag/pipeline.py` and confirmed by
  `tests/unit/test_pinecone_lightrag_recovery.py`, which drives the real pipeline offline):
  * LightRAG flushes every derived store, including the vectors, **before** it writes the durable
    PROCESSED status ("status is the commit record"), so a failed or lost vector flush never leaves a
    document recorded as processed.
  * A document left **PROCESSING** (PENDING, PARSING or ANALYZING) by a crashed run is reset to
    PENDING and reprocessed automatically by the next `apipeline_process_enqueue_documents`
    (`_AUTO_RESUME_DOC_STATUSES`); the re-flush addresses the same ids, so it is idempotent.
  * A document that **failed** (for example because the vector flush raised) is marked FAILED and is
    **not** retried automatically: it needs an explicit manual retry. The test shows a FAILED document
    staying FAILED across a restart.
  * On abort the pipeline calls `drop_pending_index_ops`, so a stale buffer is never re-flushed.
  * This relies on the document-status storage being durable; the default JSON status storage's own
    crash behaviour is not tested here (the Task 17 brief requires that before relying on it).
  * Not verified: LightRAG's document-deletion recovery (its purge-journal mechanism) beyond the fact
    that the adapter's deletes are idempotent.
* There are no distributed transactions and no multi-process consistency: two processes writing the
  same namespace do not observe each other's buffers; callers that need cross-process visibility must
  flush first.

## 10. LightRAG hooks for model isolation

The index (via its tags) binds the model, so there are no per-model sibling containers:
`model_container_name` returns `None`; `unvouched_sibling_containers` is `[]`;
`vector_space_adoption_pending` and `adopt_vector_space` are `False` (there is no unrecorded marker
to adopt); `drop_sibling_models` reports success with nothing to do. The adapter never enumerates or
touches other indexes.

## 11. Private-API risks

* `STORAGES`, `STORAGE_IMPLEMENTATIONS` and `STORAGE_ENV_REQUIREMENTS` are not public API;
  `required_methods` lists only `query` and `upsert` while the real abstract set has ten methods. A
  test pins the abstract set and signatures. `lightrag.kg.factory` binds `STORAGES` at import, so
  only in-place edits work; the loader check at registration detects a change.
* `check_storage_env_vars` accepts empty variables and reads `os.environ`, not `Settings`.
* LightRAG's default tokenizer downloads data on first use; some LightRAG backends use `pipmaster` to
  install packages at import time (the Neo4j task must confirm `neo4j` is installed so nothing is
  installed at runtime). The adapter imports none of them.
* The reserved barrier record and metadata flag are conventions of this adapter. Anyone querying the
  index directly (outside the adapter) must apply the same `pp_reserved == False` filter.
* The Pinecone SDK 10.x is new: response shapes (`response_info`, `IndexModel` accessors) were read
  from source and are covered by wrapper tests with stubs, and confirmed live only by the smoke test.

## 12. Dependency footprint

`lightrag-hku==1.5.8` (Task 16): LightRAG plus 41 packages. `pinecone==10.3.0` (Task 17): six new
packages — `pinecone`, `h2`, `hpack`, `hyperframe`, `msgspec` 0.22.0 and `orjson` 3.13.0 — and about
160 lines of `uv.lock`; `httpx` and `anyio` were already installed. mypy treats `lightrag` as untyped
(override in `pyproject.toml`).

## 13. Upgrade checklist (any change of either pin)

1. Read the release notes; confirm the version is stable.
2. `uv add "<package>==<new>"`; run `tests/unit/test_pinecone_*.py`. The abstract-set and signature
   test fails first if LightRAG's interface changed.
3. Re-inspect `lightrag/kg/__init__.py`, `lightrag/kg/factory.py`, `LightRAG.__post_init__` and
   `lightrag/base.py`; re-check every optional hook in §7 and §10.
4. Re-read the Pinecone SDK's `ResponseInfo`, `AsyncIndex.upsert/query/fetch/delete` and
   `IndexModel` accessors; re-run the live smoke test (a new index and approval are required).
5. Update this document and `docs/DEVELOPMENT_STATUS.md`.

## 14. Verification

Offline (no network; dummy credentials; fake embedding and LLM functions; stub tokenizer; temporary
directories): `tests/unit/test_pinecone_layout.py` (pure rules), `test_pinecone_index.py` (SDK wrapper
against stub SDK objects and the SDK's real exception classes), `test_pinecone_vector.py` (adapter vs
`tests/unit/pinecone_fake.py`, an in-memory index with namespaces, cosine scores, filters, per-write
LSNs, eventual consistency, failure injection) and `test_pinecone_registration.py` (registration,
loader, credentials, real `LightRAG` construction and lifecycle against the fake),
`test_pinecone_lightrag_recovery.py` (LightRAG's reprocessing rules with the adapter) and
`test_pinecone_live_cleanup.py` (the live test's cleanup rules). Mutation checks
confirmed that breaking the threshold boundary, the reconcile wait, the deletion confirmation, the
relation filter, drop scoping, flush ordering or the retry bound makes a test fail.

Live (separately approved, on the permanent `policypilot` index): `tests/integration/test_pinecone_live.py`,
supported by `tests/integration/pinecone_smoke.py` and `pinecone_cleanup.py`, all tested offline.

* **Gate:** skipped unless `PINECONE_LIVE_SMOKE=task17` is set in the shell for that run
  (never in `.env`; the name deliberately avoids the `POLICYPILOT_` prefix, which the strict settings
  loader rejects when the name is not a setting), `PINECONE_API_KEY` is set and `PINECONE_INDEX_NAME` is exactly `policypilot`.
* **Synthetic vectors:** deterministic, 1024-dimensional, derived from text by a hash; no embedding
  provider or LLM is called; every record carries `synthetic=True`. The code lives only under
  `tests/` (a test scans `app/` for it). The vectors carry the production model label read from the
  index tag, but exist only inside the deletable smoke namespaces; the guard refuses any non-synthetic
  write.
* **Exact six namespaces:** two generated workspaces (`smoke` + 8 lowercase hex) x
  `chunks|entities|relationships`. A `GuardedIndexClient` (adapter reads, writes, deletes) and a
  `GuardedRawIndex` (namespace listing and `delete_namespace` only) raise `NamespaceViolation` before
  any request when a namespace is outside the six (application names, `smoke`-shaped names that are
  not owned, and the default namespace included). The guard's call log is checked at the end.
* **Preflight (before any write):** the index must be dense, cosine, 1024-dimensional and tagged; none
  of the six names may already exist; non-smoke namespaces are snapshotted.
* **Cleanup:** a `try/finally` session that always runs (also after a failed test or API call), deletes
  only the six owned namespaces with retries, verifies by listing, and fails the run (chained to the
  original error) if anything remains. It never creates, deletes or reconfigures the index: no such
  operation exists in the guarded surfaces and static tests scan the live files for index-management
  calls, embedding-provider use and private SDK paths.
* **Supplementary checks (not proof):** namespace names and record counts of non-smoke namespaces are
  compared before and after. Counts are eventually consistent and cannot show that a record was or was
  not touched; the safety argument is that the guard never lets a request name another namespace. Run
  with no concurrent application writes, and preferably before any application data exists.
* **Private delete-LSN diagnostic:** `tests/integration/test_pinecone_delete_lsn_diagnostic.py` is a
  separate file, **deferred and unapproved for execution**, needing a second gate
  (`POLICYPILOT_PINECONE_DELETE_LSN_DIAGNOSTIC=approved-separately`) and the same exact-six guard. It
  is the only place that touches the SDK's private `_http`. **Known defect, not fixed here:** that gate
  name has the `POLICYPILOT_` prefix the strict loader rejects, exactly like the smoke gate's old
  name, so it must be renamed (and re-tested) when the diagnostic is approved.

### Live verification (2026-12-09, permanent index `policypilot`)

* **Pre-checks:** one index in the account; `Ready`; dense, 1024, cosine; serverless AWS `us-east-1`;
  deletion protection on; tags `policypilot_embedding_model=text-embedding-3-large` and
  `policypilot_embedding_dim=1024`; 0 vectors and no namespaces; API key present (never printed);
  `scripts.check` green; the namespace-guard tests green.
* **Offline gate, test isolation:** with real credentials in `.env`, two tests failed because
  importing `lightrag.base` runs `load_dotenv(".env", override=False)` in the working directory and
  copies the real values into `os.environ`; `Settings(_env_file=None)` disables only pydantic's dotenv
  source, and `env_ignore_empty=True` had hidden this while the values were empty. Both tests now use
  the `isolated_settings_env` fixture (assertions unchanged) and pass with and without a local `.env`.
* **Gate rename:** `POLICYPILOT_PINECONE_LIVE_SMOKE` made `load_settings()` raise (unknown
  `POLICYPILOT_*` name), so all seven tests errored in fixture setup with no Pinecone request. The gate
  is `PINECONE_LIVE_SMOKE=task17`; a test checks the name and that the old name opens nothing.
* **Run 1:** 6 passed, 1 failed. In `test_relation_deletion_by_filter_is_confirmed_for_all_matches` the
  deletion assertions passed (10 matches before, none after) and the last assertion failed: it queried
  the survivors with the fixed probe vector, whose cosine with them is +0.0855 and -0.0237, below the
  inclusive threshold of 0.2, so nothing could be returned. A test-design error, not an adapter defect.
* **Corrected verification:** after the deletion the 10 Acme relations are absent and both survivors are
  present by exact ID (with the expected `src_id`/`tgt_id`), and each survivor is retrieved by querying
  with its own synthetic vector. Threshold, deletion assertions, barrier behaviour and namespace guards
  are unchanged.
* **Run 2:** 7 passed in 17 s (index validation; round trip across namespaces; workspace isolation;
  delete by id and barrier hidden; relation deletion by filter; drop scoped to its namespace; restart and
  crash; nothing outside the six namespaces addressed). The output reports no API request counts.
* **What this shows, and does not:** on this index the validation and `IndexModel` accessors, the
  LSN bookkeeping the adapter requires on upsert and query, delete by metadata filter with the
  `pp_reserved` live filter, barrier ordering, namespace isolation and scoped drop all behaved as
  modelled. Not individually asserted: the 404 on deleting a missing namespace, and whether Pinecone
  returns an LSN header on delete (the diagnostic's question). Synthetic vectors say nothing about
  retrieval quality, real embeddings, bulk-load cost or rate limits.
* **Cleanup:** the session deletes only the six generated namespaces and verifies by listing; no failure
  was reported. Before and after both runs the index was unchanged (same host, configuration and tags)
  and had 0 vectors and no namespaces. The index was never created, deleted or reconfigured by a test.
* **Final offline result:** `scripts.check` 1332 passed, 10 skipped, 14 deselected; format, lint, types
  and tests PASS.
