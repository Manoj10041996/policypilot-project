# PolicyPilot

Agentic RAG and knowledge-graph assistant that answers disputes and compliance questions for the
fictional Harborline Bank with cited, date-aware answers. Learning project; not an authorized banking deployment.

**Status:** the backend answers case, deadline, regulation and document questions over the whole
indexable corpus (329 versions), before and after the change releases, using only local models for
documents. Answer quality is **weak**: the baseline run wrongly refused 41 of 117 questions, mainly
because a hand-written relevance filter rejects correct passages. Results, costs and failures:
[`submission/EVAL_REPORT.md`](submission/EVAL_REPORT.md). Design:
[`submission/ARCHITECTURE.md`](submission/ARCHITECTURE.md). OCR of the 7 scanned PDFs is a
**restricted capability**: its accuracy targets failed, so OCR text only helps locate evidence and is
never quoted or trusted on its own (decision D57). Decisions and open issues:
[`docs/DEVELOPMENT_STATUS.md`](docs/DEVELOPMENT_STATUS.md).

**Demo video:** not recorded yet.

## Quick start

After [Setup](#setup), [the version catalog](#prerequisite-1-for-document-questions-the-version-catalog-offline-free)
and [the local models](#local-models-no-paid-indexing):

```powershell
# ingest: index the corpus with local models (the dry run of the same command prints the hash)
uv run --locked python -m scripts.ingest --all --include-provisional --workspace corpuslocal --embedding-model stella_en_400M_v5-ffeb2b7 --embedding-dim 1024 --extraction none --execute --approve-plan <plan_hash>

# ask: a case question needs no model, key or index
uv run --locked python -m scripts.ask --question "When was provisional credit due for HL-2025-002252, and was it met?"
```

## Prerequisites

| Tool | Version | Notes |
|:--|:--|:--|
| Git | any recent | |
| uv | ≥ 0.11.4 | Enforced by `required-version` in `pyproject.toml`; check with `uv --version` |
| Python | 3.13.12 | Pinned in `.python-version`; uv selects it, or downloads it if missing |
| Docker with Compose | verified with Docker 29.7.2 | Only for OCR of the scanned PDFs and the `ocr`-marked tests |

## Setup

Commands are for PowerShell; they also work in Git Bash except where noted.

```powershell
git clone https://github.com/Manoj10041996/policypilot-project.git
cd policypilot-project

# Supplied data: read-only upstream reference clone, pinned and without line-ending conversion
git clone -c core.autocrlf=false https://github.com/fnusatvik07/p1-policypilot.git p1-policypilot
git -C p1-policypilot switch --detach 799585d

# Create .venv and install the locked dependencies and the app package
uv sync --locked

# Local settings (never committed); fill in values only when a later phase needs them
Copy-Item .env.example .env        # Git Bash: cp .env.example .env
```

`p1-policypilot/` and `.env` are ignored by Git. Never edit files inside `p1-policypilot/`.

## Verify the installation

```powershell
uv lock --check
uv run --locked python -c "import app; print(app.__version__)"
uv run --locked pytest -v
```

Expected: the lock check passes, the import prints `0.1.0`, and all tests pass.

## Quality checks

```powershell
uv run --locked python -m scripts.check
```

Runs, in order and always all four: `ruff format --check .`, `ruff check .`, `mypy app scripts`
(strict) and `pytest -m "not live and not ocr"`. It prints a PASS/FAIL summary and exits 0 only if every check
passes, otherwise 1. Everything runs offline: tests not marked `live` cannot open network
connections (see `tests/conftest.py` for the guard and its limits). The API integration tests are
skipped on Windows (the guard blocks the loopback connection asyncio needs there) and run on Linux,
including CI. The corpus inventory and corpus parsing integration tests need the reference clone, so CI skips them;
the symbolic-link test is skipped where links cannot be created (Windows without that privilege).
To fix formatting locally, run
`uv run --locked python -m ruff format .`.

## Configuration

Settings come from environment variables and an optional `.env` file in the current directory,
using the names in `.env.example` (environment variables win over `.env`). Empty values count as
unset, unknown `POLICYPILOT_*` names are rejected, and errors never print values. No credential or
budget is needed to start the API; paid operations will require `POLICYPILOT_MAX_RUN_COST_USD`.

## Ask a question

```powershell
uv run --locked python -m scripts.ask --question "When was provisional credit due for HL-2025-002252, and was it met?"
uv run --locked python -m scripts.ask --question "What is the status of HL-2025-000778?"
uv run --locked python -m scripts.ask --question "When is provisional credit due for HL-2025-002252?" --as-of 2018-06-01
```

These three need only the reference clone: no key, no network, no model and no other build step.
The command prints one JSON response (`answer`, `as_of`, `as_of_source`, `citations`,
`tool_evidence`, `reg_refs`, `refused`, `refusal_reason`). `--as-of` selects which rules apply
and always wins; without it a case question uses the case's notice date and anything else uses
today. Exit codes: 0 an answer or a refusal; 2 unusable input or configuration, a paid call that
was not allowed, or a budget stop.

| Question | Evidence | Needs |
|:--|:--|:--|
| Case number and a deadline word | case record, deadline calculator, the governing regulation paragraph | reference clone |
| Case number otherwise | allowlisted case fields (no personal data) | reference clone |
| A regulation section (`12 CFR 1005.11`, "Regulation Z") | dated local regulation text | `--allow-paid` |
| Anything else | eligible chunks of the sample index | both prerequisites below, `--allow-paid` |

Without `--allow-paid` no paid or live call is made, whatever `.env` holds. With it you also need
`OPENAI_API_KEY`, a priced `POLICYPILOT_CHAT_MODEL` and `POLICYPILOT_MAX_RUN_COST_USD` (the cap
for that run; usage is logged to `artifacts/ask/usage.jsonl`). The question, with internal
account identifiers masked, and the offered passages are sent to OpenAI.

### Prerequisite 1 for document questions: the version catalog (offline, free)

```powershell
uv run --locked python -m scripts.build_catalog
```

About a minute. It records which versions exist and supplies the canonical text that quotes are
copied from. See "Version catalog" below.

### Prerequisite 2 for document questions: the sample index (paid and live)

Indexes `CPS-SOP-211` versions 1 and 2 (26 chunks) into the `task19samplev2` workspace. It needs
Prerequisite 1, `docker compose up -d neo4j`, a Pinecone index named by `PINECONE_INDEX_NAME`,
`OPENAI_API_KEY`, `PINECONE_API_KEY`, `NEO4J_PASSWORD`, both model settings and a budget cap.

```powershell
$keys = "CPS-SOP-211@v1", "CPS-SOP-211@v2"
$options = "--workspace", "task19samplev2", "--manifest-path", "artifacts/task19/manifest_v2.json",
  "--max-output-tokens", "3000", "--reasoning-effort", "none",
  "--fallback-max-output-tokens", "6000", "--known-large-chunk", "CPS-SOP-211@v1:1"

uv run --locked python -m scripts.ingest --keys $keys @options            # dry run: offline, free
$env:SAMPLE_INDEXING_EXECUTE = "task19"
uv run --locked python -m scripts.ingest --keys $keys @options --execute  # paid
```

The dry run was checked with these options. The `--execute` line has not been re-run since the
sample was first indexed (Task 19, about $0.80 including failed attempts).

The model is offered at most 200 passages and 24,000 characters; if more were eligible, the answer
says how many were left out.

A document answer is the model's choice of passages, copied word for word by code. Code rejects
a passage about a different duty from the one asked (and, for "how long" questions, one stating
no period), but that check cannot prove that a passage answers the question: read the quote.

## Evaluate

```powershell
uv run --locked python -m scripts.run_evaluation --checkpoint dev                       # all types
uv run --locked python -m scripts.run_evaluation --checkpoint dev --qtype database --qtype fact --limit 5
```

`dev` runs the development questions only. `--qtype` repeats and `--limit` is per type. Without
`--allow-paid` nothing is sent to a model: a question that needs one is recorded as **not run**,
never as a refusal, and the exit code is 1 (0 when every selected question ran, 2 when the run
was refused). A paid run also needs a run budget that covers the printed estimate
(`--dry-run` shows it); **no paid evaluation has been run**.

`baseline`, `release_1`, `release_2` and `release_3` run all 117 questions, take no filter and
are refused unless the whole corpus of that state is indexed. With the local models they make no
paid call:

```powershell
$env:POLICYPILOT_DOCUMENT_INDEX = "corpuslocal"; $env:POLICYPILOT_SELECTOR = "local"
$env:PINECONE_INDEX_NAME = "policypilot-stella"; $env:POLICYPILOT_REQUEST_TIMEOUT_SECONDS = "200"
uv run --locked python -m scripts.run_evaluation --checkpoint baseline
```

A run cannot be resumed: a stopped one starts again.

Each run writes a new folder under `artifacts/evaluation/<checkpoint>/` (Git-ignored): the
manifest (commit, code and configuration hashes, corpus and release state), records,
`predictions.jsonl`, scores, metrics by question type with latency and token usage, and
`review.csv`. Code can check refusals, dates, citation versions, verbatim quotes, references and
tool use. It cannot tell whether an answer is right or a quote supports it, so answered questions
stay `unverified` until you write `correct` or `incorrect` in `review.csv` and re-score:

```powershell
uv run --locked python -m scripts.run_evaluation --checkpoint dev --rescore <run folder>
uv run --locked python -m scripts.run_evaluation --checkpoint dev --compare <earlier run folder>
```

## Source inventory (read-only)

```powershell
uv run --locked python -m scripts.inventory            # JSON summary on stdout
uv run --locked python -m scripts.inventory --entries  # plus one record per file
```

Lists every file under `p1-policypilot/data/corpus` (or `--reference-root`, default
`POLICYPILOT_REFERENCE_ROOT`) with its system (top-level folder), format, size, SHA-256 of the
original bytes and a status. It reconciles the files with `data/registry/dms_export.csv`. Statuses
come from **structural checks only**: PDF header and `%%EOF`, an intact Office Open XML package
with its main part, UTF-8 HTML with an `<html>` element, and email `From`/`Date` headers without
parse defects. Passing them does not mean the text can be extracted; that is decided by the
parsers in a later phase. Duplicate registry paths and identical-content files are listed, not
resolved. It writes nothing. Exit code 0 means every file is structurally valid and reconciled,
1 means problems are listed in the output, and 2 means the input or configuration is unusable.

At reference commit `799585d` the command exits 0. It reports 364 files (5 systems, 6 formats,
all structurally valid) and 365 registry rows, with no unregistered files and no missing paths. One
registry path has two rows, and two pairs of files have identical content.

## Metadata reconciliation (read-only)

```powershell
uv run --locked python -m scripts.reconcile_metadata            # JSON summary on stdout
uv run --locked python -m scripts.reconcile_metadata --entries  # plus one record per registry row
```

Compares every row of `data/registry/dms_export.csv` with what its document prints (document
ID, title, version, status, effective date, owner) in its front and back matter and running
header/footer. Each field gets an outcome such as `agree`, `conflict`, `document_only`,
`registry_only` or `unverified_ocr`; values are kept raw and in comparison form with their
location. Selections are provisional; conflicts, ambiguous registry rows and unverified OCR
select nothing, and nothing is resolved or written. Archive folders, printed archive markings and
file-name versions are flags, not evidence. Every registry row is listed; when a document could
not be compared the row says why (for example `ocr_transcript_unavailable`). Exit code 0 means
the report was produced; 2 means the input or configuration is unusable. At reference commit
`799585d`, with the local OCR transcripts, all 365 rows are compared in about 90 s.

## Version catalog (SQLite)

```powershell
uv run --locked python -m scripts.build_catalog   # writes POLICYPILOT_CATALOG_PATH, prints a JSON summary
```

Records the corpus and registry as the catalog's baseline (default
`artifacts/catalog/catalog.sqlite`, Git-ignored): every physical file with its SHA-256, parse
outcome and exact canonical text (hash-checked on every read, OCR eligibility kept); every
registry row with its full Task 10 result; one version per `(doc_id, version)` with each metadata
value's confirmation and evidence; path mappings; and every identity issue (collisions,
ambiguous paths, unresolved identities, unavailable files). Identity comes only from Task 10
evidence; files without it stay unresolved with their text. Validity is not inferred and no
version is marked eligible for retrieval; collisions are blocked. History is append-only. The
catalog is written to a temporary file and replaces the target only after integrity checks; a
repeated build of the same baseline changes nothing, and a different baseline is refused. Exit
codes: 0 recorded or unchanged, 2 unusable input/configuration/catalog, 3 different baseline
already recorded. At reference commit `799585d`, with the local OCR transcripts, the build takes
about 90 s and the catalog is about 36 MB.

## Lifecycle coverage (offline)

Needs the version catalog. Derives, for every baseline version, when it applies, and writes why.

```powershell
uv run --locked python -m scripts.lifecycle_report --as-of 2022-01-01 --as-of 2026-11-24
```

The report (`artifacts/lifecycle/coverage.json`, Git-ignored) puts each of the 338 versions in one
category and lists all 364 files. At reference commit `799585d`: **98 confirmed**, **211
provisional**, **27 unresolved**, **2 blocked** (the `DOP-210@v2` and `DOP-211@v2` collisions).

- A start date stated by both registry and document is confirmed; by only one, provisional.
- An end comes from what a document states (a `Supersedes` or `Replaces` row, a dated expiry or
  withdrawal); or, always provisional, from the registry marking a version superseded when the
  next version of the same document starts later; or it is open when the status is active or
  final and nothing contradicts it. Otherwise it is unknown, and the version is never evidence.

Provisional versions are used, and an answer that quotes one says so. Version numbers, file dates
and "newest" decide nothing. The rules read wording: an unusually phrased withdrawal could be
missed, and a wrong registry date would be trusted as provisional.

## Change releases (offline)

Needs the version catalog above. Releases apply in order, each to a copy of the previous state.

```powershell
uv run --locked python -m scripts.apply_changes --release p1-policypilot/changes/release-01_2026-11-25
uv run --locked python -m scripts.apply_changes --release p1-policypilot/changes/release-02_2026-11-27
uv run --locked python -m scripts.apply_changes --release p1-policypilot/changes/release-03_2026-11-28
```

Each release is published as `artifacts/releases/release_N/` (`state.sqlite` and `report.json`) only
when all of it succeeded; `artifacts/releases/journal.jsonl` records every attempt. The baseline
catalog is only read. Every event, path and payload SHA-256 is checked before anything is written.
Running a published release again changes nothing, and other content under the same release number
is refused. A new version starts on the event's `effective_from`, which may be in the future, and
never overwrites the earlier one. `RETIRE` ends validity and keeps the history. `DELETE` removes
what is at the path: the content is no longer evidence, and the catalog keeps it for audit. Exit
codes: 0 applied or unchanged, 2 unusable input (nothing published), 3 index not confirmed.
`scripts.ask` answers from a release state when `POLICYPILOT_RELEASE` is set.

To also maintain an index, start a new state folder, build the baseline index once, then add
`--offline-index` to every release:

```powershell
uv run --locked python -m scripts.apply_changes --build-baseline-index --state-dir artifacts/releases-indexed
uv run --locked python -m scripts.apply_changes --release p1-policypilot/changes/release-01_2026-11-25 --offline-index --state-dir artifacts/releases-indexed
```

This index is file-backed LightRAG with hash "embeddings" and no extraction model. It shows that
only changed versions are added or removed; it **cannot answer questions**. The index that answers
questions is brought up to a release with `scripts.ingest --release N` (see below).

## Corpus ingestion readiness (offline, read-only)

```powershell
uv run --locked python -m scripts.ingest --validate    # about 65 s; writes artifacts/ingest/readiness.json
uv run --locked python -m scripts.ingest --all --dry-run --max-output-tokens 3000 `
  --reasoning-effort none --fallback-max-output-tokens 6000 --max-retries 0
```

`--validate` re-parses the whole reference corpus with the production parsers and reconciles it
with the catalog baseline twice, independently: the 364 physical files (parsed, OCR-only, failed,
unsupported, empty; hash and text compared with the catalog; unversioned files; duplicates) and
the 338 logical document versions (confirmed, provisional, collision, no text, no quotable
text; chunks checked to be verbatim). It also fingerprints every file's text under the
normalization rules (below). It exits 0 only when every file and version reconciles, every parser
is clean and normalization changed no content (1 otherwise, with the report kept). `--all --dry-run` needs that report,
selects the confirmed, indexable versions (provisional identities only with
`--include-provisional`) and prints chunk counts, the adaptive worst-case cost, an empirical
cost reference from the Task 19 ledger, and a plan hash. Neither command makes a network or model
call. `--all` also refuses a report that is missing, older than the current rules or no longer
matching the catalog. Full-corpus execution is described below; it has been run with local models,
**never with paid ones** beyond a 25-version pilot.
Indexing named versions (`--keys ... --execute`) is the Task 19 path; it now journals each
version, isolates document-specific failures and never retries a failed version without
`--retry-failed`.

### Full-corpus indexing with paid models (only a 25-version pilot has run)

Writes approved versions into a new workspace in Pinecone, Neo4j and JSON storage. It needs the
readiness report, the Neo4j container, the Pinecone index, `OPENAI_API_KEY`, `PINECONE_API_KEY`,
`NEO4J_PASSWORD` and `POLICYPILOT_MAX_RUN_COST_USD`. Set the budget **before** the dry run: it is
part of the plan hash.

```powershell
$options = "--all", "--include-provisional", "--workspace", "corpusv1",
  "--max-output-tokens", "3000", "--reasoning-effort", "none",
  "--fallback-max-output-tokens", "6000", "--max-retries", "0"

uv run --locked python -m scripts.ingest @options --dry-run --max-versions 25   # free; prints plan_hash
$env:CORPUS_INDEXING_EXECUTE = "corpusv1"
uv run --locked python -m scripts.ingest @options --execute --max-versions 25 --approve-plan <plan_hash>   # paid pilot
```

For the full run, raise the budget if needed, dry-run again without `--max-versions` and approve
the new hash. The same workspace continues: indexed versions are skipped. Run the same command
again after a budget stop or an interruption; versions that failed for another reason need
`--retry-failed`. Keep the computer awake: a laptop entering standby stalls the run. A changed budget or configuration needs a new dry run and approval.

- **Spending:** every request is reserved in `artifacts/ingest/<workspace>/usage.jsonl` before it
  is sent, assuming one token per byte of input and the whole output allowance, so the cap holds
  for requests in flight and after a crash. A failed or cancelled request stays counted. The cap
  is computed at the local price table and excludes Pinecone charges; it is not a provider limit.
- **Workspaces:** sample (`task19...`) and smoke-test names are refused, as is a workspace that
  already holds other data.

To answer from a finished index, set `POLICYPILOT_DOCUMENT_INDEX=corpusv1` (unset: the
two-version sample). Only versions recorded as `processed` are searched.

**After a release** has been applied (see Change releases), bring the same workspace up to it.
Index the baseline first and capture its evaluation, because deletions remove evidence from the
index:

```powershell
uv run --locked python -m scripts.ingest @options --release 1 --dry-run    # lists additions and removals
uv run --locked python -m scripts.ingest @options --release 1 --execute --approve-plan <plan_hash>
```

Then set `POLICYPILOT_RELEASE=1` to answer from that state (0 is the baseline).

### Local models (no paid indexing)

Embeddings come from Stella (pinned revision) and graph extraction from a local Ollama model, so
indexing costs nothing. It needs the optional packages, Ollama, and a Pinecone index bound to the
Stella model (`policypilot-stella`, 1024 dimensions, cosine):

```powershell
uv sync --locked --group local
ollama pull qwen3.5:4b
ollama create policypilot-extract -f docker/ollama/Modelfile
ollama create policypilot-select -f docker/ollama/Modelfile.select

$env:PINECONE_INDEX_NAME = "policypilot-stella"
$env:CORPUS_INDEXING_EXECUTE = "corpuslocal"
$local = "--all", "--include-provisional", "--workspace", "corpuslocal",
  "--embedding-model", "stella_en_400M_v5-ffeb2b7", "--embedding-dim", "1024",
  "--extraction", "local", "--extract-family", "OB", "--extract-family", "MEMO",
  "--extract-family", "POL", "--extract-family", "CPS-SOP", "--extract-chunk-limit", "900"
uv run --locked python -m scripts.ingest @local --dry-run              # prints plan_hash
uv run --locked python -m scripts.ingest @local --execute --approve-plan <plan_hash>
uv run --locked python -m scripts.build_graph --workspace corpuslocal --execute
```

Every version is searchable; only the listed families (up to the chunk limit, about eight hours
on a 6 GB GPU) also get model-extracted entities. The graph built by `scripts.build_graph` covers
all versions from catalog facts and literal text. After a release is applied, add `--release N`
to both commands. Then answer from it with `POLICYPILOT_DOCUMENT_INDEX=corpuslocal`.

`POLICYPILOT_SELECTOR=local` chooses passages with the local model instead of the paid one;
`scripts.compare_selectors` compares the two on ten development questions.

### Text normalization and fingerprints

The extracted text is the authoritative evidence: retrieval, embeddings and citations use it
unchanged. A normalized view (`app/ingestion/normalization.py`) is used only for fingerprints,
duplicate detection and ingestion readiness. It removes invisible characters, unifies spacing and
line breaks, composes Unicode (NFC) and writes curly quotes, hyphens and the ellipsis plainly. A
long dash stays as written beside a number or currency sign, where it may be a minus sign or a
range, and the minus sign is never changed; case, digits, symbols and markup are left alone.

The readiness report lists files whose normalized text is equal as **duplicate candidates**, with
every path and version. They are leads for a person: nothing is merged, and no identity or
metadata changes.

## OCR of the scanned PDFs (restricted capability)

```powershell
docker compose build ocr                                 # pinned image policypilot-ocr:1
docker compose run --rm ocr                              # transcripts into artifacts/ocr
uv run --locked python -m scripts.ocr_accuracy --role development
uv run --locked pytest -m ocr                            # container tests (needs Docker)
```

The container (Tesseract 5.5.0, tessdata_best `eng`, no network, read-only code and corpus)
writes one fingerprinted transcript per scanned PDF to `artifacts/ocr/`, under a writer lock, and
publishes `generation.json` only after a complete run; readers refuse unfinished or mismatched
generations. The `pdf-ocr` parser builds documents from those transcripts. Every OCR block is
`recognized_only` unless it matches a user-reviewed reference transcription of the same page
image. `scripts.ocr_accuracy` compares transcripts with the reference transcriptions in
`artifacts/ocr_reference/` and writes a report there; the targets are fixed in code and the
current results fail several of them (see `docs/TASK_09B_OCR.md`). Transcripts, references,
page images and reports stay under the Git-ignored `artifacts/`.

## API

```powershell
uv run --locked uvicorn app.main:app      # serves http://127.0.0.1:8000
```

`GET /health` returns `{"status":"ok","version":"0.1.0"}` with an `X-Request-ID` header. It is a
liveness check only and contacts no external service.

`GET /health/ready` checks, without creating anything or calling a hosted service, that the case
database, calendar and catalog can be used (`503` otherwise), and reports the document index and
graph store.

`POST /ask` takes `{"question": "...", "as_of": "YYYY-MM-DD", "case_id": "HL-..."}` (only
`question` is required) and returns the same response as `scripts.ask`:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/ask -ContentType application/json `
  -Body '{"question":"When was provisional credit due for HL-2025-002252, and was it met?"}'
```

A refusal is a `200` with `"refused": true`. Errors have one shape, `{"error", "detail",
"fields"}`: `422 invalid_request` (field names only; the input is never echoed), `503
paid_calls_disabled`, `budget_exhausted` or `not_configured`, and `500 internal_error`. Paid model
calls need `POLICYPILOT_API_ALLOW_PAID=true` on the server, `OPENAI_API_KEY` and a budget. The
server keeps its own ledger (`artifacts/api/usage.jsonl`), so the budget also counts what was
spent before a restart; if a crash leaves a torn last line, paid questions fail until it is
repaired. There is **no authentication**: keep it on loopback. The interactive schema is at `/docs`. Application logs are JSON lines on stderr
with allowlisted fields only. Stop the server with Ctrl+C.

## Run in Docker

```powershell
docker compose up -d --build --wait backend     # starts Neo4j and the API on 127.0.0.1:8000
curl.exe http://127.0.0.1:8000/health/ready
docker compose logs --tail=100 backend
docker compose stop backend                     # never `down -v`: that deletes the graph
```

The image holds code and locked dependencies only; `p1-policypilot/` is mounted read only and
`artifacts/` holds ledgers and indexes. Credentials come from `.env` at run time. Build the
version catalog first (`scripts.build_catalog`), or the server reports `not_ready`.

## Check the submission

```powershell
uv run --locked python -m scripts.verify_submission              # --release 3 for that state
```

It checks the files in `submission/`, one prediction per public question, and that every quote is
in the cited version word for word. It does not check that answers are right.

## Continuous integration

GitHub Actions (`.github/workflows/ci.yml`) runs on every push, pull request and manual dispatch, on
`ubuntu-24.04` with uv 0.11.4 and the Python version from `.python-version`. It runs only
`uv python install`, `uv lock --check`, `uv sync --locked` and
`uv run --locked python -m scripts.check`, so CI and local checks are identical. The workflow token is
read-only, actions are pinned to commit SHAs, and no secrets or reference data are used. Recent runs:
`gh run list --workflow ci.yml`.

## Project documents

- `CLAUDE.md`: development rules for this repository
- `p1-policypilot/PROBLEM_STATEMENT.md` and `p1-policypilot/docs/`: supplied brief, data guide, submission rules and live APIs
