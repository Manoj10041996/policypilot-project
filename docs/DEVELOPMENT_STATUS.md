# PolicyPilot — Development Status

Last verified: 2026-12-13 (full-corpus indexing wiring: **completed offline, never run live**;
commit `03b01db`, merged into `main` as `332e8bd`, pushed, CI run 49113462882 success; see below. Previous: 2026-12-13, corpus lifecycle eligibility: **completed**; commit `9e10552`, merged
into `main` as `5683fa7`, pushed, CI run 49103145273 success; see Corpus lifecycle below. Previous: 2026-12-13, Task 11 — normalization and fingerprinting: **completed**; commit
`c0b04dc`, merged into `main` as `325683d`, pushed, CI run 49093748009 success; see Task 11 below.
Previous: 2026-12-13, Phase 8 slice 1 — evaluation **infrastructure** complete, offline:
commit `2aa3cf9`, merged into `main` as `4d71115`, pushed, CI run 49078945703 success; the AI
evaluation itself has **not** been run and no answer accuracy is known; see Phase 8 below. Previous: 2026-12-12, Phase 7 — change releases, offline: merged into `main` as `076d547`,
pushed; CI run 49072743788 success; `scripts.ask` does not read release states yet; see Phase 7
below. Previous: Phase 6 — agent and answers, first slice: merged into `main`; one live
smoke test of each model route passed from `2a4e95d`; see Phase 6 below. Previous: baseline lifecycle pilot, **CPS-SOP-211 v1/v2 only**: commit
`07db1d2` on `feat/baseline-lifecycle`, `--no-ff` merge `47c4490`; offline and post-merge checks
passed; its real-corpus test **skips in CI**; see the pilot entry below. Previous: Phase 5 — deterministic tools, offline: **completed**; commits
`57be752`, `843e914`, `403609d` on `feat/deterministic-tools`, `--no-ff` merge `d11d308`, documentation
`5ad3de2`; pushed; CI run 48946031232 success on `5ad3de2`; the live eCFR smoke test and the
focused evaluations are **pending**; see Phase 5 below. Previous: 2026-12-11, Task 21 — evidence retrieval, graph-linked retrieval, as-of enforcement and
conflict resolution, offline: **completed**; commits `ae11a95`..`99645ef` on `feat/evidence-retrieval`, `--no-ff` merge `5753cca`, pushed; CI run
48791950197 success on `5753cca`;
see Task 21 below. Previous: Task 20 — corpus-level ingestion orchestration, offline: **completed**; commit
`ca558c0` on `feat/initial-ingestion-orchestration`, `--no-ff` merge `ee080da`, pushed; CI run
48760977352 success on `ee080da`. Full-corpus execution remains disabled pending Task 11, compatibility
verification and budget approval. Previous: Task 19 — small-sample LightRAG indexing of `CPS-SOP-211@v1`/`@v2`:
**completed**; commit `1d51ecf`, `--no-ff` merge `d93c45e`, then two test-isolation corrections
(`d72fae5` merged as `9cde090`; `be1dc43` merged as `df364d8`) after CI failed twice on pushed
commits; CI run 48753214305 success on `df364d8`; cumulative paid spend $0.79547939 of the $1.00
cap. Previous: 2026-12-10, Task 18 — graph and KV integration:
completed, commit `8663a13`
(amended from `8759e47` to correct a test-count typo; tree unchanged), `--no-ff` merge `c21db11`
on `main`; pushed `e0f76b1..c21db11`; CI run 48480380986 success, pages-build-deployment
48480379491 success. Previous: Task 17 — Pinecone vector storage adapter, completed, commit
`b9378fb`, integrated with the embedding evaluation by `42e7945`, `--no-ff` merge `27e16dd`,
documentation `e0f76b1`; pushed, CI run 48381618724 success).
Update this file at each phase boundary.

## 1. Scope

PolicyPilot is a learning project: an agentic RAG and knowledge-graph assistant for the
fictional Harborline Bank disputes team. Requirements come from the upstream brief
(`p1-policypilot/PROBLEM_STATEMENT.md`, `p1-policypilot/docs/*.md`); working rules are in
`CLAUDE.md`; the approved architecture is `docs/policy-pilot-final.drawio.html`.

Completed so far: Tasks 01–10 (repository preparation, bootstrap, quality checks, CI, contracts and
health endpoint, read-only source inventory, parsers for every supplied format, OCR of the 7
scanned PDFs, read-only metadata extraction and registry reconciliation), pushed to `main`.
Task 09B is a restricted capability: its implementation is complete but its accuracy targets
failed (D57). Task 13, the SQLite version catalog (identity, provenance, path history, canonical
text; D62–D70), is merged and pushed (`f7c340c`). Task 14, pure version and lifecycle
eligibility primitives (D71–D80), is merged and pushed (`7195b4c`). Task 15, the Neo4j container
(D81–D83), and Task 16, the Pinecone adapter contract (D84–D86), are merged and pushed. Task 17,
the real Pinecone vector adapter and the embedding-model evaluation (D87–D106), is merged and
pushed. Task 18, native Neo4j graph storage for LightRAG, the Neo4j database guard, and
code-only (no LLM) lineage and regulation links checked against the catalog (D107–D116), is
merged and pushed (`c21db11`). Task 19 (D117–D124) indexed two document versions (26 chunks) into the
production stores as a small sample; it is completed, merged and pushed (`df364d8`, CI success).
Phase 5 added deterministic tools under `app/tools/` (case-database access, deadline
calculation, regulation evidence; D140–D150), merged and pushed (CI success on `5ad3de2`).
Phase 6 (D155–D161, `--no-ff` merge `aa4ed5b`) adds a question-answering workflow and `scripts.ask` over them.
A baseline lifecycle pilot derives facts for one document family, CPS-SOP-211 v1/v2 (D151–D154).
No corpus-wide lifecycle derivation, release application, rule table, authority
rules or bulk corpus indexing exists yet; answering is limited to the Phase 6 slice; Task 11 (normalization and fingerprinting) is done (D176–D179).

## 2. Workspace

| Item | Value | How verified |
|:--|:--|:--|
| Implementation repository | `C:\policypilot-project` | `git status --short --branch` |
| `main` | Task 18 merge `c21db11`, equal to `origin/main`; pushed, CI run 48480380986 success | `git rev-parse main origin/main`, `git ls-remote origin refs/heads/main` |
| Feature branches | `feat/python-bootstrap` at `4b6f12d`, merged; kept locally and on `origin`. `chore/quality-checks` at `f72442a`, merged; kept local only. `chore/ci-workflow` at `104e5f6`, merged; kept locally and on `origin` (pushed for CI verification, D23). `feat/app-contracts` at `35a8caf`, merged; kept locally and on `origin` (pushed for CI verification, D31). `feat/source-inventory` at `e99a187`, merged; kept local only. `feat/html-email-parsers` at `3fec024`, merged; kept local only. `feat/xlsx-pptx-parsers` at `ba14bd8`, merged; kept local only. `feat/pdf-docx-parsers` at `cff5b6a`, merged; kept local only. `feat/ocr-scanned-pdfs` at `cca81a6`, merged; kept local only. `feat/metadata-reconciliation` at `e6c5c32`, merged; kept local only `feat/version-catalog` at `cf55a06`, merged; kept local only. `feat/temporal-eligibility` at `59c95aa`, merged; kept local only. `feat/pinecone-vector-storage` at `b9378fb`, merged; kept local only. `feat/embedding-eval-infrastructure` at `b179a41`, merged; kept local only (its worktree `C:\policypilot-embedding-eval` is also kept). `feat/graph-kv-integration` at `8663a13` (Task 18), merged; kept local only. | `git branch -vv`, `git ls-remote --heads origin` |
| GitHub Actions | enabled; all actions allowed; default workflow token read-only | `gh api repos/…/actions/permissions`, `…/actions/permissions/workflow` |
| Writable remote | `origin` → `https://github.com/Manoj10041996/policypilot-project.git` (public; owner has admin rights; `main` unprotected) | `gh repo view`, `gh api …/branches/main` |
| Reference repository | `p1-policypilot/` — read-only, ignored by the implementation repo | `git check-ignore -v p1-policypilot` |
| Reference remote | `origin` → `https://github.com/fnusatvik07/p1-policypilot.git` (upstream; never push) | `git ls-remote` shows `HEAD` = `799585d` |
| Reference commit | `799585d2cd0dd240c52252346fb61a0a59f85c59`, working tree clean | `git -C p1-policypilot status --short --branch` |
| Reference line endings | repository-local `core.autocrlf=false` (system config `true`; global unset) | `git -C p1-policypilot config --local --get core.autocrlf` |
| Architecture diagram | `docs/policy-pilot-final.drawio.html`, 77,992 bytes, SHA-256 `fba7feff1c38f278bafcc9425bbdc9355c4333d4de764cc8402823778edb8c4f` | `sha256sum` |

### Installed tools

| Tool | Version |
|:--|:--|
| Claude Code | 2.1.336 (requirement: ≥ 2.1.295) |
| uv (used) | 0.11.4 — `C:\Users\yendl\AppData\Local\Programs\Python\Python311\Scripts\uv.exe` |
| uv (conflicting, not used) | 0.9.24 — `C:\Users\yendl\.local\bin\uv.exe` (see section 7) |
| Python (`.venv`, uv-managed CPython) | 3.13.12, pinned in `.python-version` |
| pytest (dev group) | 9.2.0 |
| Ruff (dev group) | 0.17.6 |
| mypy (dev group) | 2.4.1 |
| PyYAML (dev group) | 6.0.4 |
| FastAPI / Starlette | 0.165.1 / 1.10.0 (runtime; pulls `opentelemetry-api` 1.46.0, which FastAPI's telemetry uses; telemetry is switched off in `create_app`) |
| Pydantic / pydantic-settings / python-dotenv | 2.14.4 / 2.16.4 / 1.2.4 (runtime) |
| Uvicorn | 0.55.0 (runtime) |
| httpx2 (dev group) | 2.18.0, required by Starlette 1.10's `TestClient` (plain `httpx` is a deprecated fallback) |
| CI actions | `actions/checkout` v7.0.1 (`3d3c42e5…`), `astral-sh/setup-uv` v10.4.2 (`36300bab…`) |
| actionlint (Docker, local review only) | `rhysd/actionlint:1.7.12`, image digest `sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667` (release commit `914e7df2…`) |
| Docker Compose | v5.4.0 |
| Git | 2.53.0.windows.1 |
| GitHub CLI (`gh`) | 2.106.1, authenticated as `Manoj10041996` |

### Supplied reference material (`p1-policypilot/`)

| Path | Content |
|:--|:--|
| `PROBLEM_STATEMENT.md`, `README.md` | Brief and overview |
| `docs/` | `DATA_GUIDE.md`, `SUBMISSION.md`, `LIVE_APIS.md` |
| `data/corpus/` | 364 bank documents (docx, html, pdf, eml, xlsx, pptx) from 5 systems |
| `data/registry/dms_export.csv` | Document registry (not always correct) |
| `data/db/` | Case DB: `harborline_disputes.sqlite`, CSV, Postgres scripts |
| `data/real/` | Versioned Reg E/Z/CC, Federal Register, CFPB guidance/enforcement, complaints, calendar; `MANIFEST.json` |
| `changes/` | `release-01_2026-11-25`, `release-02_2026-11-27`, `release-03_2026-11-28` (7 events) |
| `eval/questions_public.jsonl` | 117 public questions, 10 types |
| `scripts/real/` | Public-data fetch scripts (rewrite data; do not run) |
| `video/` | Walkthrough material |

## 3. Completed work

### Task 01 — Repository preparation (commit `3a68133`, pushed)

1. Verified upstream documents, folders, architecture diagram, remotes, branch and working trees.
2. Made `CLAUDE.md` standalone (no imports, no `.claude/` dependency) and aligned it with the
   actual workspace, reference-data paths, Python 3.13 and the line-ending rule.
3. Restored the reference checkout's original bytes. 306 supplied text files had been checked out with CRLF
   line endings because the system Git config sets `core.autocrlf=true`. They were rewritten from commit
   `799585d` under the repository-local `core.autocrlf=false` and the index was rebuilt. There was no re-clone
   and no deletion.
4. Restored `p1-policypilot/.gitignore` from `799585d` (user-approved).
5. Extended the root `.gitignore` with `.env.*`, `*.env`, `!.env.example`, `*.pyc` and `.cache/`.

### Task 02 — Python project bootstrap (completed; PR #1, merge commit `f16f4c2`)

Feature commit `4b6f12d` (`chore: bootstrap Python project with uv`) on `feat/python-bootstrap`, merged into
`main` through [PR #1](https://github.com/Manoj10041996/policypilot-project/pull/1) with merge commit
`f16f4c28c9b8261e13aab6735901b851b9fc69b7` (parents `3a68133`, `4b6f12d`). Post-merge verification passed
(section 5).

1. Reused the existing `.venv` (Python 3.13.12; `pyvenv.cfg` untouched). Before syncing it contained
   no installed packages, so nothing was removed.
2. Added `.python-version` (`3.13.12`) and pytest 9.2.0 as a dev-only dependency (`uv add --dev pytest`).
3. Wrote the bootstrap tests first (`tests/unit/test_bootstrap.py`). Red run: 4 failed, 5 passed (`app` missing,
   package metadata missing, isolated import failing, `.env.example` missing).
4. Configured `uv_build` for the root-level `app/` package, `required-version = ">=0.11.4"` and pytest
   (`testpaths`, `live` marker, `--strict-markers`, `--import-mode=importlib`). Updated `uv.lock` with uv;
   the project is now installed in editable mode.
5. Created `app/__init__.py` (version read from installed metadata), `.env.example` (empty credentials,
   documented defaults, model IDs and cost budget unset) and `README.md` (uv setup).
6. Added `build/`, `dist/` and `*.egg-info/` to `.gitignore`. Added GitHub Flow rules to `CLAUDE.md`
   (since replaced by the simplified workflow, D11).

### Documentation update after Task 02 (direct commit to `main`, user-approved)

Recorded Task 02 completion and replaced GitHub Flow in `CLAUDE.md` with the simplified individual
workflow (D11, D13), including the PowerShell Git pull guidance.

### Task 03 — Offline quality checks (completed; local `--no-ff` merge `42f6d35`)

Feature commit `f72442a43517709859e8ed718da0ced008612804` (`test: add offline quality checks`) on
`chore/quality-checks`, merged locally into `main` with `git merge --no-ff` as
`42f6d35865f960fd0c26efe7f12b5ab951050a25` (parents `30e5159`, `f72442a`). No pull request (simplified
workflow, D11). Post-merge verification passed (section 5).

1. Added `.gitattributes` (`* text=auto eol=lf`; diagram `-text`; binary formats). The system
   `core.autocrlf=true` had checked out 10 tracked text files with CRLF. They were rewritten from the
   index as LF. `git add --renormalize .` staged nothing, because stored content was already LF.
   The diagram stayed byte-identical.
2. Added Ruff 0.17.6 and mypy 2.4.1 as dev-only dependencies (`uv add --dev`); `.venv` reused.
3. Wrote the tests first: `tests/unit/test_check.py` (14 runner tests with a fake command runner),
   `tests/unit/test_network_guard.py` (5 guard tests) and `tests/unit/test_smoke.py` (1 offline smoke test).
   The red run failed as expected (`scripts` missing, guard and smoke tests failing).
4. Implemented `scripts/check.py` and `tests/conftest.py` (offline network guard), and configured Ruff
   (line length 100, rules E/W/F/I/B/UP/SIM, reference data and artifacts excluded), mypy
   (`strict`, `app` and `scripts`) and pytest (`-p pytester`).
5. Ruff reformatted `tests/unit/test_bootstrap.py` (layout only; all 9 bootstrap tests unchanged and passing).
6. Updated `README.md` and `CLAUDE.md` (`scripts.check` contract, starter state).

### Task 04 — Continuous integration (completed; local `--no-ff` merge `3fd91fb`)

Feature commit `104e5f6b31d7fb1a449df2bb7f36416599900f17` (`ci: run reproducible offline checks`) on
`chore/ci-workflow`, pushed and verified by GitHub Actions, then merged locally into `main` with
`git merge --no-ff` as `3fd91fb5bd743a15c38f954fcf50c5fef96c3d76` (parents `4676450`, `104e5f6`). No pull
request. Local post-merge verification and the GitHub Actions run on `main` passed (section 5).

1. Created `chore/ci-workflow` from verified `main` (`4676450`, equal to `origin/main`).
2. Looked up and verified the latest releases with `gh api`: release tag → commit SHA, not a pre-release or
   draft, and the required inputs present in `action.yml` at that commit.
3. Added PyYAML 6.0.4 as a dev-only dependency (`uv add --dev pyyaml`); `.venv` reused.
4. Wrote `tests/unit/test_ci_workflow.py` first (9 contract tests). Red run: 9 failed (`ci.yml` missing).
5. Created `.github/workflows/ci.yml`. Green run: 9 passed. A mutation check applied 9 deliberate
   violations to a scratch copy, and each was caught by its intended test.
6. Updated `README.md` and `CLAUDE.md` (CI contract and starter state).
7. Reviewed concurrency against the official GitHub documentation and corrected it (D22, test-first). Ran
   actionlint through Docker: no findings.

### Task 05 — Configuration, contracts and health endpoint (completed; local `--no-ff` merge `8bb94aa`)

Feature commit `35a8caf33f94a17e974749836d051d659a8bfca2` (`feat: add application contracts and health
endpoint`) on `feat/app-contracts`, pushed and verified by GitHub Actions, then merged locally into `main`
with `git merge --no-ff` as `8bb94aae4f98ac23f963228cfe1a609bc3a459e8` (parents `90c9b4c`, `35a8caf`). No
pull request. Post-merge verification passed locally and on GitHub Actions (section 5).

1. Verified dependency releases on PyPI (not yanked, Python 3.13 support) and added FastAPI,
   pydantic-settings and Uvicorn (runtime) and httpx2 (dev; see D26).
2. Checked identifier shapes read-only against the supplied metadata: 336 registry document IDs and 6
   release-event IDs, versions 1–4, and 8,182 case IDs (all `HL-YYYY-NNNNNN`). One registry ID mixes
   case (`...-v4`), so `DocId` accepts letters of either case. No IDs are invented for blank registry rows.
3. Tests first. Red run: 5 new test modules failed to import (`app.core`, `app.api` missing); the 38
   existing tests still passed.
4. Implemented settings (`app/core/config.py`), JSON logging (`app/core/structured_logging.py`), the
   date contract (`app/core/dates.py`), schemas (`app/schemas/`), `GET /health` (`app/api/`) and the
   ASGI entry point (`app/main.py`). Added `POLICYPILOT_LOG_LEVEL` to `.env.example`.
5. Green: 179 unit tests pass. The 9 API integration tests cannot start on Windows under the offline
   network guard (section 7, item 12), so they are skipped on Windows only (D30); they pass on Linux.
   A manual loopback Uvicorn check passed.
6. Evaluation integrity: while listing the question file's field names during Task 05 planning, one
   reference answer was printed by mistake. It is not used anywhere in code, tests, fixtures, prompts
   or rules; all test data is synthetic. Future inspections must print field names only.
7. Declared `pydantic` and `python-dotenv` as direct runtime dependencies (the code imports them; both
   were already installed transitively). The PyPI package named `dotenv` was not used: it is a
   deprecated third-party package that only depends on `python-dotenv`.

### Task 06 — Source inventory and loader (completed; local `--no-ff` merge `d799ecf`)

Feature commit `6a3a5adbb09edc097b3665fee6f2d33838aaf1dc` (`feat: inventory source documents`) and rules
commit `e99a1876def8ee7a417c00fc091ace5711180a5b` (`docs: add ingestion rules`) on `feat/source-inventory`,
merged locally into `main` with `git merge --no-ff` as `d799ecf51f761a9b2e56143a562de1e9b9dee82e` (parents
`16dddc1`, `e99a187`). No pull request; the feature branch was not pushed. Post-merge verification passed
locally and on GitHub Actions (section 5).

1. Read the user-supplied `.claude/rules/ingestion.md` (committed separately as `docs: add ingestion rules`
   after user approval) and inspected the corpus and registry read-only before designing.
2. Tests first: `tests/unit/test_inventory.py`, `tests/unit/test_inventory_cli.py` and
   `tests/integration/test_corpus_inventory.py`. Red run: all three failed to import
   (`No module named 'app.ingestion'`).
3. Implemented `app/ingestion/inventory.py` (stdlib and Pydantic only; no new dependencies) and the
   thin CLI `scripts/inventory.py`. Updated `README.md` and the `CLAUDE.md` starter state.
4. Real corpus (reference `799585d`): 364 files; 5 systems (email 20, policy-portal 65,
   shared-drive 9, sharepoint 173, wiki 97); 6 formats (docx 159, html 98, pdf 66, eml 20, xlsx 13,
   pptx 8); all 364 structurally valid; 365 registry rows; 0 unregistered files; 0 missing registry
   paths. Reported, not resolved: one registry path with two rows
   (`sharepoint/Disputes Ops Library/Reference/Approval Authority Matrix.xlsx`, rows 355 and 356:
   XLS-APPROVAL v1 `superseded` and v2 `active`, one file on disk) and two identical-content pairs
   (POL-001 v3 PDF and its shared-drive "(copy)"; the liability-limits wiki page and its SharePoint
   copy). The data guide says "one row per file", but the registry has 365 rows for 364 files.
   No checksums are supplied for corpus files (`MANIFEST.json` covers only `data/real/`), so SHA-256
   values are recorded but cannot be compared.

### Incident — reference clone moved into `docs/` (2026-12-07, recovered)

Just after 08:00 local time, while Task 07 was starting, the contents of `p1-policypilot/` were moved
into this repository's `docs/` folder by something outside this workflow (cause not confirmed; the
old clone's config showed it had been open in VS Code, so an accidental drag-and-drop is plausible).
626 of the 628 tracked files were moved; the clone's `.git`, its unused `.venv`, `.gitignore` and
`.nojekyll` were lost (not in the Recycle Bin). Nothing was staged or committed.
Recovery (user-approved, no destructive commands): the filesystem was confirmed stable (two identical
snapshots, 30 s apart); the 626 files were copied to `C:\policypilot-recovery-2026-12-07\` and the
copy verified by SHA-256 manifest; upstream was re-cloned with `--no-checkout -c core.autocrlf=false`
(`main` at `799585d`); every moved file was compared with its commit blob (626 identical, 2 missing,
0 different, 0 extra); the 9 items were moved back without overwriting; `git reset -q` (index only)
and `git restore --source=HEAD -- .gitignore .nojekyll` completed the clone. Verified afterwards:
clean status at `799585d`, all 628 files identical to the commit, MANIFEST 218/218, release files 5/5,
364 corpus files, 365 registry rows, `scripts.inventory` exit 0, `scripts.check` all PASS, and the
implementation files and Task 07 dependency change unchanged. The backup is kept at the user's request.

### Task 07 — HTML and email parsers (completed; local `--no-ff` merge `2ef19c0`)

1. Added `beautifulsoup4==4.15.0` (runtime, user-approved; pulls `soupsieve` 4.1.4; ships type hints)
   with `uv add`. HTML uses BeautifulSoup's standard-library `html.parser` backend; email uses only
   the standard `email` package.
2. Tests first: `tests/unit/test_parsed_document.py`, `test_parse_html.py`, `test_parse_eml.py`,
   `test_parsers_dispatch.py` and `tests/integration/test_parse_corpus_html_eml.py`. Red run: 5
   collection errors (`app.ingestion.models` / `app.ingestion.parsers` missing).
3. Implemented the shared contract `app/ingestion/models.py` (`ParsedDocument`, `TextBlock`,
   `SourceLocator`, `TableCell`, `HeaderField`, `EmailMessage`) and `app/ingestion/parsers/`
   (`base.py`, `html_parser.py`, `email_parser.py`, `parse_document` in `__init__.py`).
4. Real corpus: all 98 HTML and 20 email files parse with 0 failures and 0 warnings: 759 headings
   (equal to the `h1`–`h6` tags), 308 table rows (equal to the `<tr>` elements; every data cell maps
   to its column header), 3,376 list items, 1,368 paragraphs, 60 email header blocks; email message
   counts equal separators + 1, and each email's canonical text equals its decoded body.

### Task 08 — XLSX and PPTX parsers (completed; local `--no-ff` merge `b864995`)

1. Added `openpyxl==3.1.5` and `python-pptx==1.0.2` (runtime; python-pptx pulls lxml 6.2.1,
   Pillow 13.0.0, XlsxWriter 3.3.5) and `types-openpyxl==3.1.5.20261204` (dev) with `uv add`.
   python-pptx ships `py.typed`; mypy configuration unchanged.
2. Tests first: `tests/unit/test_parse_xlsx.py` (23), `test_parse_pptx.py` (15),
   `tests/integration/test_parse_corpus_xlsx_pptx.py` (8), plus contract (+14) and dispatch tests.
   Red run: the 2 parser modules missing; 9 contract/dispatch failures; 8 corpus errors.
3. Contract (backward-compatible): `TableCell.ref` (cell coordinate), `BlockKind.SPEAKER_NOTES`,
   validated `SourceLocator.cell_range` (requires `sheet`), `PendingBlock.sheet/cell_range/slide`;
   shared `CELL_SEPARATOR` (HTML now uses it too). New `app/ingestion/parsers/ooxml.py`: structural
   pre-check, load-error wrapping and raw core properties; `xlsx_parser.py`; `pptx_parser.py`.
4. First green run found 2 parser defects, both fixed test-first: an unbounded openpyxl `iter_rows`
   creates cells from A1 (widened the used area), and an uncached formula cell at the end of a row
   was trimmed away (now kept as an empty cell). 3 test-side mistakes were corrected: openpyxl cannot
   reload an empty chart sheet it wrote; the corpus uses absolute relationship targets
   (`/xl/worksheets/sheet1.xml`); a spot-check value came from a survey regex that skipped texts
   over 80 characters (the parser's text matched the slide XML).
5. Real corpus: all 13 workbooks and 8 decks parse with 0 failures and 0 warnings: 26 sheet headings,
   365 table rows (every stored cell present with its sheet, coordinate and value; 13 bold header
   rows; 13 About sheets without headers); 126 slide headings, 510 paragraphs, 126 speaker-notes
   blocks, all equal to the slide and notes XML read independently. Core properties are generator
   output (workbooks: `dc:creator` = `openpyxl`, 2026-11-23; decks: python-pptx template, "Steve
   Canny", 2013) and are stored raw, never used as dates.

### Task 09A — PDF and DOCX parsers (completed; commit `cff5b6a`, `--no-ff` merge `a5017eb`, documentation `780bf66`; pushed, CI run 48045481588 success)

Task 09 is split by user decision: 09A parses PDFs with a text layer and DOCX files; 09B (OCR for the
7 image-only PDFs) needs a separate plan and approval.

1. Survey (read-only, standard library; no PDF library installed for it): 66 corpus PDFs, 710 pages.
   59 are tagged PDF 1.7 from LibreOffice Writer (627 pages: H1 59, H2 911, H3 1,015, H4 150;
   4,101 list items; 228 tables with 2,070 rows, every first row bold; header/footer lines marked
   `/Artifact` on every page; every glyph maps to Unicode). 7 are PDF 1.3 scans (83 pages, one
   935×1210 grayscale JPEG per page, about 110 DPI on a Letter original): CT-2018-01, CT-2020-02,
   IA-2021-07, CT-2023-03, CT-2025-02, IA-2025-02, QA-RPT-2025. DOCX: 159 corpus + 5 release
   payloads; Heading1–4, ListBullet/ListNumber (one numbering instance, no restarts), 895 tables
   with bold first rows, header and footer parts in every file; no tracked changes, comments, notes,
   images, fields, merged or nested cells. No document exists as both PDF and DOCX.
2. Added `pdfplumber==0.11.11` (MIT; pulls pdfminer.six 20260107, pypdfium2 5.15.2,
   charset-normalizer, cryptography, cffi, pycparser) and `python-docx==1.2.0` (MIT) with `uv add`.
   Both ship `py.typed`; mypy configuration unchanged. `CLAUDE.md` records the library decision.
3. Tests first: `tests/unit/test_parse_pdf.py` (23, PDFs written byte by byte by the new test
   helper `tests/unit/pdf_builder.py`), `test_parse_docx.py` (21), corpus test
   `tests/integration/test_parse_corpus_pdf_docx.py` (12, expectations from a standard-library
   PDF/DOCX reader), contract (+10) and dispatch tests. Red run: the parser modules missing
   (collection errors); 8 contract/dispatch failures.
4. Spikes before the code: pdfplumber's document-level structure tree credits every MCID to the
   element's own page, but 437 marked-content references in the corpus point at another page
   (paragraphs continuing after a page break), so the parser walks the tree itself through
   pdfminer objects. Words are never joined with invented spaces: of 10,784 line breaks between
   marked-content pieces of one element, 10,528 carry the space in the PDF itself; the 8 of the
   other 256 that were inspected are real joins (`post-` + `implementation`, `S:` +
   `\CPS\Disputes`, `Unauthoriz` + `ed` in narrow table cells), so inserting spaces would corrupt
   them.
5. Contract (backward-compatible): `SourceLocator.page_end` (only after `page`; validated),
   `HeaderField.pages` (PDF pages, strictly increasing) and `HeaderField.part` (DOCX part) for
   page-furniture provenance, `PendingBlock.page/page_end`. `load_error` moved to `base.py`
   (re-exported by `ooxml.py`). New `pdf_parser.py` and `docx_parser.py`; both registered, so every
   supplied format now has a parser.
6. Defects found during the green phase were all in test code: a fixture compared python-docx row
   objects by identity (never true), the PDF builder could not encode U+F0B7 in WinAnsi and wrote
   tag names with unescaped spaces, and the corpus oracle cut nested `<< >>` dictionaries and used a
   non-recursive release glob. No parser defect was found by the corpus run.
7. Real corpus: 59 text PDFs parse with 0 warnings (2,135 headings, 3,905 paragraphs, 4,101 list
   items: 3,153 bullets and 948 printed numbers, 2,070 table rows with 228 header rows, 99 blocks
   crossing a page break; header/footer values with their pages; `pdf:` information fields); the 7
   scans fail with `no text layer on any of N pages (images only); OCR required`. All 164 DOCX
   files parse with 0 failures and 0 warnings (4,473 headings, 5,060 paragraphs, 10,423 list items
   with 2,536 continuous numbers, 7,756 table rows with 895 header rows; header and footer text
   with its part). Parsing time on Windows: about 35 s for the PDFs and 12 s for the DOCX files.

### Task 09B — OCR for the 7 scanned PDFs (implementation complete; accuracy acceptance FAILED; commit `cca81a6`, `--no-ff` merge `6f1d084`; pushed, CI run 48135867258 success)

Full plan, decisions, acceptance criteria, progress, frozen results and limitations:
`docs/TASK_09B_OCR.md`. Accepted by the user (2026-12-08) as a **restricted-capability
implementation, not an accuracy-passed implementation**.

- **Implementation: complete.** Pinned OCR container (`policypilot-ocr:1`, Tesseract 5.5.0,
  tessdata_best eng; no network; code mounted read-only), transcript store with atomic writes,
  writer lock and complete-generation check, OCR PDF parser (version 2) with per-block citation
  eligibility, source-span verification against reviewed references bound to the page image hash,
  accuracy measurement with pre-registered targets. All 7 scans parse (1,609 OCR blocks).
- **Accuracy acceptance: failed.** Frozen code/config; held-out (14 fresh pages, measured once):
  body CER 0.0048 pass, table shape 1.0 pass; critical tokens 0.908, furniture lines 0.0,
  furniture fields 0.843, cell assignment 0.956, cell text 0.869, block kind 0.905 — all **fail**;
  metadata fields not measurable on held-out (development: 0.729, fail). Targets unchanged.
- **Consequence:** every OCR block is `recognized_only`. It may help locate candidate evidence but
  cannot independently support answers, exact citations, authoritative metadata or trusted graph
  relationships; only source-verified OCR spans are eligible evidence (decision D57). The 29
  reference transcriptions are unreviewed (`pending_user_review`).
- Downstream rules approved by the user (2026-12-08), part of D57: a chunk mixing eligibilities
  takes the weakest; metadata read from OCR text is stored only as an unverified candidate with
  its OCR provenance; graph entities/relationships from `recognized_only` chunks are untrusted,
  flagged, and resolve only to candidate pages.
- `tests/integration/test_parse_corpus_html_eml.py` was found truncated outside the session
  (one line cut mid-expression, SyntaxError); a backup and its diff are in `artifacts/backups/`,
  and the committed version was restored (no content was lost: the change added nothing).
- References, page images and transcripts live under `artifacts/` (Git-ignored).

### Task 10 — Metadata extraction and registry reconciliation (commit `e6c5c32`, `--no-ff` merge `19b3c85`; pushed, CI run 48219104265 success)

Scope approved by the user (2026-12-08) with ten refinements: read-only and deterministic; flag
missing and conflicting values, never guess; preserve raw values, comparison forms, locations,
registry row numbers and citation eligibility; account for every registry row. Field-level
authority, change releases, discrepancy resolution and lifecycle decisions are later tasks.

1. Survey (read-only): registry 365 rows; blanks — `doc_id` 29 (20 emails, 9 shared-drive),
   `version` 44, `status` 51, `effective_date` 71; one path with two rows (Approval Authority
   Matrix, v1 and v2); 120 rows in history folders (`_Archive`, `Archive (do not use)`,
   `_Versions`, `_page-history`, `Legacy`): 108 `superseded`, 11 blank, 1 `active` (POL-011 v1).
   Documents print metadata in a "Document Control"/cover table ("Field | Value" or
   "Field | Detail"), `Label: value` lines (wiki pages, minutes, back matter of agreements and
   reports), the XLSX "About" sheet and the running header/footer; glossaries, findings and
   related-document tables reuse the same label words deeper in the body.
2. Tests first: `tests/unit/test_metadata_extract.py` (34), `test_metadata_reconcile.py` (35),
   `test_reconcile_metadata_cli.py` (6), `tests/integration/test_metadata_corpus.py` (9), a
   `--help` smoke test; builders in `tests/unit/metadata_builders.py`. Red run: 3 collection
   errors (modules missing). First green run 73/73; three deliberate rule breaks (body labels
   read, OCR trusted, issue date as effective date) each made tests fail. The first corpus run
   exposed two extractor defects, fixed test-first (2 red, then green): `|`-separated label
   lines (LTR letters) and an incomparable value counted as an internal conflict.
3. Code: `app/ingestion/metadata.py` (candidates: `extract_metadata`, `normalize`, fixed label
   list), `app/ingestion/reconciliation.py` (`reconcile_row`, `unavailable_row`,
   `reconcile_reference_root`), `scripts/reconcile_metadata.py` (read-only CLI, exit 0 report /
   2 unusable input). No new dependency; the Task 09B OCR modules are reused unchanged.
4. Real corpus (`uv run python -m scripts.reconcile_metadata`, about 90 s): 365/365 rows
   compared (with the local OCR transcripts; without them the 7 scans are
   `ocr_transcript_unavailable` and 358 are compared); 364 files, none unregistered.

   | Field | agree | conflict | document_conflict | document_only | registry_only | neither | unverified_ocr | not_comparable |
   |:--|--:|--:|--:|--:|--:|--:|--:|--:|
   | doc_id | 230 | 1 | 0 | 9 | 98 | 20 | 7 | 0 |
   | title | 143 | 2 | 0 | 0 | 216 | 0 | 4 | 0 |
   | version | 304 | 1 | 0 | 24 | 9 | 20 | 7 | 0 |
   | status | 81 | 76 | 0 | 15 | 54 | 29 | 7 | 103 |
   | effective_date | 228 | 1 | 0 | 44 | 65 | 27 | 0 | 0 |
   | owner | 321 | 7 | 4 | 0 | 26 | 0 | 7 | 0 |

   Flags: `blank_status_in_history_location` 11, `ambiguous_registry_rows` 2,
   `active_in_history_location` 1 (POL-011 v1); no file-name version disagreed with the
   registry or the document, and no archive-marked copy (46) is registry-`active`.
   Examples: POL-001 v3 — registry effective date blank, document 2022-03-01 (`document_only`);
   printed "Status: Active" vs registry `superseded` (`conflict`, 68 such rows, 67 of them in
   history folders); XLS-ESC v4 registry ID `XLS-ESC-v4` vs printed `XLS-ESC`; seven XLSX owners
   differ from the registry; four documents name two different owners (`document_conflict`, e.g.
   DOP-219 v1 table "Gregory Hale" vs footer "Priya Raman"). `registry_only` means no labelled
   candidate was found, not that the document lacks the value (wiki pages and decks print their
   ID only in a heading or title slide, which is not read).

### Task 13 — SQLite version catalog (commit `cf55a06`, `--no-ff` merge `f7c340c`; pushed, CI run 48230305569 success)

Numbered Task 13 by the user. Task 11 (normalization and fingerprinting) remains deferred and is
not part of this work. Plan approved by the user (2026-12-08) with twelve refinements (decisions
D62–D70); implementation approved with Decision B confirmed: file-name email IDs stay
candidates and unknown email versions stay unresolved (no version 1 is invented).

1. Evidence checked first: Task 10 selections give 338 distinct `(doc_id, version)` keys. The
   shared-drive "Error Resolution Policy 2022 (copy).pdf" has a document-derived identity
   (POL-001 v3, `document_only`, 3 printed candidates) and the same bytes as the archived
   POL-001 v3 (refinement 8). "Provisional Credit Procedure FINAL.docx" (prints DOP-211 v2) and
   "Investigation timelines - Greg edits.docx" (prints DOP-210 v2) have bytes different from
   the archived versions of those identities. The email IDs exist only in file names.
2. Tests first: `tests/unit/test_catalog_identity.py` (35), `test_catalog_store.py` (30),
   `test_build_catalog.py` (11), `tests/regression/test_version_identity.py` (8),
   `tests/integration/test_catalog_corpus.py` (13), a `--help` smoke test and a settings default
   test; builders in `tests/unit/catalog_builders.py`. Red run: 5 collection errors (modules
   missing) and 2 failures (smoke, settings default).
3. Code: `app/storage/catalog_models.py` (records, enums, `version_key`),
   `app/storage/catalog.py` (schema, constraints, append-only triggers, transactions, hash-checked
   reads), `app/ingestion/identity.py` (file identity, field combination, provisional
   classification), `app/ingestion/catalog_build.py` (pure baseline plan, writer, safe
   publication, accounting summary), `scripts/build_catalog.py` (CLI, exit 0/2/3), setting
   `POLICYPILOT_CATALOG_PATH`. `app/ingestion/reconciliation.py` was split into
   `load_reference_documents` and `reconcile_documents` (behaviour unchanged; unregistered files
   are now parsed too, so their text can be kept). No new dependency (standard `sqlite3`,
   SQLite 3.50.4, `STRICT` tables).
4. Real corpus (`uv run python -m scripts.build_catalog`, about 90 s, catalog about 36 MB): 364
   files, all parsed (with the local OCR transcripts); identity status: 338 resolved, 4
   collision, 21 unresolved, 1 ambiguous path. 365 registry rows: 338 resolved, 4 collision, 21
   unresolved, 2 ambiguous path, 0 file unavailable. 338 versions: 218 confirmed, 118
   provisional, 2 collision (DOP-210@v2, DOP-211@v2, blocked); 336 `undetermined`, 2
   `blocked_identity_collision`; 7 with `recognized_only` OCR text. Authority tiers: policy 26,
   procedure 83, job aid 7, wiki/FAQ/email 90, unclassified 132. 362 distinct texts (two
   identical-content pairs stored once). Issues: 4 identity collisions, 1 ambiguous registry
   rows (Approval Authority Matrix), 21 unresolved identities (20 emails without a version;
   Disputes Escalation Matrix (v4): registry `XLS-ESC-v4` vs printed `XLS-ESC`). A second build
   reported `unchanged` and left the file byte-identical.
5. Schema extension (approval condition 5): history tables refuse `DELETE` and rewrites of
   identities and texts, but SQLite cannot change a `CHECK` in place, so future lifecycle and
   release tasks extend the schema with a versioned migration: bump `PRAGMA user_version`; add
   tables or nullable columns where possible; widen a `CHECK` only by rebuilding that table in
   one transaction (foreign keys off, `CREATE` new table, `INSERT ... SELECT *`, `DROP`, rename,
   recreate its triggers, `foreign_key_check`), on a copy, published only after integrity checks
   and a before/after evidence comparison. Probe on a scratch copy of the real catalog
   (widening `retrieval_eligibility` with a new value, `user_version` 2): all seven evidence
   tables identical by row count and content hash, `foreign_key_check` empty, `integrity_check`
   ok, the three `document_versions` triggers restored, `DELETE` still refused. The guards do not
   block a deliberate `DROP TABLE`; protection against that rests on this procedure and on the
   build's refusal to replace a recorded baseline. `VersionCatalog.open` refuses any other
   schema version until a migration exists.

### Task 14 — Version and lifecycle eligibility (commit `59c95aa`, `--no-ff` merge `7195b4c`; pushed, CI run 48243138179 success)

Plan approved by the user (2026-12-08) with twelve refinements; decisions D71–D80. Pure,
deterministic domain logic: no SQLite access or migration, no release files read, no retrieval,
no network, no new dependency.

1. Evidence checked first: the data guide (`RETIRE` = keep for history, remove from search;
   `effective_from` can be in the future; `supersedes` names the replaced version), the release
   events (CPS-SOP-211 v3 learned at release 1, effective 2026-12-01; OB-2026-21 v1 → v2 → v3
   corrections effective 11-25, 11-27, 11-28; WI-031 retired 11-27; a path-only DELETE of the
   unofficial DOP-211 v2 copy), and the architecture (UPSERT closes the predecessor at the new
   effective date, exclusive; RETIRE closes validity and keeps history; DELETE tombstones;
   document validity separate from rule validity). Read-only look at the catalog: 65 versions are
   registry `superseded` while their own text says `active`, so status labels cannot place
   boundaries; no baseline snapshot date is supplied, so a checkpoint is a sequence position.
2. Tests first: `tests/unit/test_lifecycle_eligibility.py` (63 cases),
   `tests/regression/test_temporal_eligibility.py` (36 cases, hand-written facts shaped like the
   three releases, checked at every checkpoint and on boundary days), builders in
   `tests/unit/lifecycle_builders.py`. Red run: both modules failed to import
   (`No module named 'app.lifecycle'`).
3. Code: `app/lifecycle/facts.py` (`Checkpoint`, the eight fact types — `VersionRecorded`,
   `SourceAttached`, `SourceRemoved`, `VersionDeleted`, `IdentityAssessed`, `ValidityStart`,
   `ValidityEnd`, `OpenEnd` — `EndCause`, `Evidence`, `first_day_not_in_force`) and
   `app/lifecycle/eligibility.py` (`lifecycle_at`, `decide`, `evaluate`, `history_versions`;
   `KnownStart`/`UnknownStart`, `KnownEnd`/`EstablishedOpenEnd`/`UnknownEnd`, `Reason`).
   It reuses `version_key` and `VersionIdentityState` from the catalog models.
4. Not in this task (pending): deriving baseline lifecycle facts from the catalog; turning
   release events into facts (change feed processor); persisting eligibility in SQLite (needs a
   schema migration, Task 13 item 5); wiring decisions into retrieval; the rule table
   (`[rule_from, rule_to)`).

### Task 15 — Docker Neo4j foundation (commit `02d32d0`, `--no-ff` merge `1230b24`; pushed, CI run 48262399403 success)

Plan approved by the user (2026-12-09), then revised (same day) to follow the workflow
Docker Hub official image → `docker/neo4j/Dockerfile` → `docker compose build` → local image
`policypilot-neo4j:5.26.34` → container → `localhost:7474` (browser) and `localhost:7687` (Bolt).
Decisions D81–D83.

1. Compatibility checked first: LightRAG 1.5.8 (`lightrag-hku` wheel read, nothing installed)
   requires the `neo4j` driver `>=5,<7`, falls back to the default database when Community
   Edition cannot `CREATE DATABASE`, and uses APOC only optionally (it has a non-APOC fallback).
   Hence Neo4j Community 5.26.34 (LTS line), APOC disabled, driver `neo4j` 6.4.1 (`uv add`).
2. Files: `docker/neo4j/Dockerfile` (only `FROM` the pinned official image plus `LABEL`s; no
   `COPY`, packages or build arguments); `compose.yaml` `neo4j` service (`build` + `image:
   policypilot-neo4j:5.26.34`, named volume `neo4j_data`, loopback-only ports, health check,
   `NEO4J_AUTH` derived at start-up from `NEO4J_USERNAME`/`NEO4J_PASSWORD`, no `${VAR:?}`);
   `app/storage/neo4j_check.py` and `scripts/neo4j_smoke.py` (bounded timeouts capped at 10 s,
   retries only for "server not reachable yet", errors carry the exception type only);
   `.env.example` note; tests `tests/unit/test_compose_neo4j.py`,
   `tests/unit/test_neo4j_check.py`, `tests/integration/test_neo4j_live.py` (`live`).
3. `.env` (ignored) received a generated random `NEO4J_PASSWORD`; nothing else in it changed.
4. Not in this task: LightRAG integration, graph indexing, vector storage, a backend service.
   `CLAUDE.md` §9 still says Neo4j is planned; it was not edited (needs approval).

### Task 16 — LightRAG Pinecone adapter contract (commit `dd18f69`, `--no-ff` merge `63eb43c`; pushed, CI run 48269989662 success)

Plan approved by the user (2026-12-09); decisions D84–D86. Contract only: no Pinecone SDK, no
Pinecone call, no indexing or retrieval, no Neo4j wiring. Full contract and risks:
`docs/PINECONE_ADAPTER_CONTRACT.md`.

1. Pin: `lightrag-hku==1.5.8` (latest stable; 1.5.9rc1 is a pre-release), installed with
   `uv add`; 41 new packages, no extras (list in the contract document, section 6).
2. Verified against the installed source with `inspect`: 10 abstract methods of
   `BaseVectorStorage`, all `async`; constructor fields `namespace`, `workspace`,
   `global_config`, `embedding_func`, `cosine_better_than_threshold`, `meta_fields`; optional
   lifecycle hooks listed in the contract; the loader (`lightrag.kg.factory.get_storage_class`)
   imports `STORAGES[name]` with `package="lightrag"`, so an absolute module path works.
3. Code: `app/storage/pinecone_vector.py` — `PineconeVectorDBStorage` (every data operation raises
   `PineconeAdapterNotImplementedError`; `initialize`/`finalize` are no-ops; construction checks
   the embedding function and a non-empty `PINECONE_API_KEY`), `register_pinecone_adapter()`
   (in-place, idempotent, conflict-refusing, validate-first, rollback, loader check) and
   `prepare_pinecone_environment(settings)` (exports the `Settings` key into `os.environ` for
   LightRAG's check without printing it). `pyproject.toml`: mypy override for the untyped
   `lightrag` package.
4. Tests (written first; red run: `ImportError: cannot import name 'pinecone_vector'`):
   `tests/unit/test_pinecone_registration.py`, 51 cases — registration, identities, idempotence,
   conflicts, rollback, changed structures, loader, credentials (missing, empty, blank), abstract
   set and signatures, constructor fields, every unsupported operation, and a real `LightRAG`
   built with three adapter instances (`chunks`, `entities`, `relationships`) that initializes and
   finalizes offline. The registries and `PINECONE_API_KEY` are restored after each test (a
   mutation check showed the credential would otherwise leak between tests); the file also passes
   when its tests run in reverse order. The offline guard blocks asyncio's Windows self-pipe, so
   the test helper lets only event-loop creation connect, and only to loopback addresses; a test
   proves non-loopback and post-creation connections stay blocked.
5. Verification (Windows, uv 0.11.4): `uv lock --check` exit 0; `uv sync --locked` exit 0;
   `pytest tests/unit/test_pinecone_registration.py -v` 51 passed (also in reverse order);
   `scripts.check` all 4 PASS, **1016 passed, 10 skipped, 6 deselected** (965 before plus 51).
6. Not in this task: the real adapter (Pinecone SDK, namespaces, dimensions, scores, deletion,
   restart, version isolation), the Neo4j graph adapter, KV/status storage tests, indexing.

### Task 17 — Pinecone vector storage adapter (completed; commit `b9378fb`, integrated with the embedding evaluation by `42e7945`, `--no-ff` merge `27e16dd`; pushed, CI run 48380892502 success)

Plan and design refinements approved by the user (2026-12-09); decisions D87–D98. Offline
implementation is done and verified; the seven live smoke tests then passed on the one permanent
index `policypilot` (items 10–14; the target was revised on 2026-12-09 from a temporary 8-dimension
index). Full contract: `docs/PINECONE_ADAPTER_CONTRACT.md`.

1. Dependency: `pinecone==10.3.0` (no extras): six new packages (`pinecone`, `h2`, `hpack`,
   `hyperframe`, `msgspec`, `orjson`), about 160 lines of `uv.lock`. `lightrag-hku==1.5.8` retained.
2. Investigation: LightRAG's deferred-embedding backends (Qdrant/Nano/FAISS) define the contract
   (buffered upsert/delete, flush on `index_done_callback`, read-your-writes, abort hooks, inclusive
   cosine threshold, strict reads). Pinecone SDK 10.3.0: `upsert` reports `lsn_committed`, `query`
   reports `lsn_reconciled`, `fetch` reports neither, and `delete()` returns `None`: Pinecone's
   data-freshness guide says deletes return the LSN header too, so the SDK discards it and offers no
   public way to read it (only the private `index._http` or raw REST); a barrier write is used instead
   (design review after the offline acceptance; hybrid option left for a decision after the live
   diagnostic).
3. Code: `app/storage/pinecone_layout.py` (pure rules), `app/storage/pinecone_index.py` (client
   interface and SDK wrapper; the only SDK importer), `app/storage/pinecone_vector.py` (adapter plus
   the Task 16 registration helpers; the skeleton and `PineconeAdapterNotImplementedError` are gone),
   `app/core/config.py` (`PINECONE_CLOUD`, `PINECONE_REGION`), `.env.example`.
4. Tests (written first; the pure-layout tests failed on import before the module existed), 364 in
   eight Pinecone files: `test_pinecone_layout.py` 90, `test_pinecone_index.py` 24 (SDK wrapper,
   stub SDK objects and the SDK's real exception classes), `test_pinecone_vector.py` 78 (adapter
   against `tests/unit/pinecone_fake.py`, an in-memory index with eventual consistency, LSNs, filters
   and failure injection; shared `pinecone_harness.py`), `test_pinecone_registration.py` 35,
   `test_pinecone_lightrag_recovery.py` 1 (real LightRAG pipeline), `test_pinecone_live_cleanup.py` 14,
   `test_pinecone_smoke_support.py` 109 (gates, synthetic vectors, exact-six guard, session) and
   `test_pinecone_production_boundaries.py` 13 (static scans of `app/`), plus new `test_config.py`
   cases and shared helpers `async_helpers.py` and `lightrag_registry_fixture.py`. Mutation checks
   (24 deliberate bugs in total, 11 of them on the smoke guard, session, gate and reserved-name rule)
   were all caught, after tests were added for the two that first survived. All Pinecone test files
   also pass in reverse order.
5. Verification (Windows, uv 0.11.4): `uv lock --check` exit 0; `uv sync --locked` exit 0;
   `pytest test_pinecone_vector.py test_pinecone_registration.py -v` passed; `scripts.check` all 4
   PASS, **1331 passed, 10 skipped, 14 deselected** (6 earlier, 7 live smoke tests and 1 live
   diagnostic).
6. Live smoke test (`tests/integration/test_pinecone_live.py`, 7 tests): written, then run only after
   separate approval, the index being ready and tagged, the key in `.env` and the shell gate (items
   10–13). The private delete-LSN diagnostic (1 test, separate file) was **not run** and stays
   unapproved (item 14). An earlier request to run the smoke test during this task was correctly
   refused by the permission system.
7. Design review after the offline acceptance (2026-12-09): the barrier is written after the deletes
   in the same namespace and every operation handles it (tests); LightRAG recovery was verified in
   source and by test: vectors are flushed before PROCESSED, a PROCESSING document is resumed
   automatically, a FAILED one is **not** retried automatically (the earlier claim that a failed
   batch is re-run on the next run was corrected); live cleanup runs in a `finally` fixture and
   touches only generated `smoke<8 hex>` namespaces.
8. Revision around one permanent index (user approval 2026-12-09, the account allows one index):
   provisional configuration `policypilot`, dense, cosine, serverless AWS `us-east-1`, deletion
   protection, `text-embedding-3-large` at 1024 (provisional at that time; final in item 10);
   workspaces starting `smoke` are reserved and refused for application data
   (class-level switch off by default, scanned in `app/`); the live test uses deterministic
   1024-dimension synthetic vectors (no provider), an exact-six-namespace guard on every write, query,
   delete and cleanup call, a `smoke_session` whose cleanup always runs and is verified, and
   namespace/count comparison as a supplementary check only; no code can create, delete or
   reconfigure the index from the smoke test; the production adapter keeps the public-SDK barrier and
   has no private-SDK dependency; `docs/EMBEDDING_MODEL_EVALUATION_PLAN.md` is a draft (not executed,
   and not reconciled because `.claude/rules/evaluation.md` is missing).
9. Assumptions that had to be confirmed live (LSN headers on a dense serverless index; delete by
   metadata filter; `pp_reserved == False` filter semantics; barrier ordering; 404 on deleting a
   missing namespace; the `IndexModel` accessors) are assessed in item 12 against the passing tests.

10. **Final permanent index (2026-12-09).** `policypilot` was created, with the user's approval, with
    the pinned SDK (`pinecone==10.3.0`, `Pinecone.create_index`, legacy dense path so that the backend field is the
    reserved `_values` of a classic Vectors API index, not a document-schema index): dense, 1024
    dimensions, cosine, serverless AWS `us-east-1`, on-demand read capacity, deletion protection
    enabled, no integrated embedding, tags `policypilot_embedding_model=text-embedding-3-large` and
    `policypilot_embedding_dim=1024`. It was the only index in the account. Describe and stats calls
    confirmed `Ready`, the configuration, the tags and an empty namespace list. The model is the
    user's engineering selection after the inconclusive embedding evaluation (candidate A, vectors
    requested from OpenAI with `dimensions=1024`; recorded on `feat/embedding-eval-infrastructure`).
    `PINECONE_INDEX_NAME=policypilot` and `POLICYPILOT_EMBEDDING_MODEL=text-embedding-3-large` are set
    in the local `.env`; no vectors were uploaded and OpenAI was not called by the live tests.
11. **Offline gate before the live run, and its two failures.** `scripts.check` first ran with the
    real credentials in `.env` and failed two tests that had passed before
    (`test_the_gate_refuses_without_a_key_or_with_another_index`,
    `test_initialize_requires_an_explicit_index_name`). Root cause: importing `lightrag.base`
    (reached by `pinecone_smoke` and `pinecone_vector`) runs `load_dotenv(".env", override=False)` in
    the working directory and copies every real `.env` value into `os.environ` at import time;
    `Settings(_env_file=None)` disables only pydantic's dotenv source, not the environment source;
    `env_ignore_empty=True` hid the problem while the values were empty. Fix (tests only, assertions
    unchanged): both tests use the existing `isolated_settings_env` fixture. They pass with the
    populated `.env` and with a working directory that has no `.env`. Second finding: the strict
    settings loader rejects unknown `POLICYPILOT_*` variables, so the gate
    `POLICYPILOT_PINECONE_LIVE_SMOKE` made all seven live tests error in fixture setup (no Pinecone
    request was made). The gate is now **`PINECONE_LIVE_SMOKE=task17`** in the test support code, tests
    and documents, with a test that the name cannot use that prefix and that the old name opens
    nothing.
12. **Live results.** Run 1 (gate renamed): 6 passed, 1 failed. The failing assertion in
    `test_relation_deletion_by_filter_is_confirmed_for_all_matches` queried the two surviving
    relations with the fixed probe vector `[1, 0, …]`; its cosine with the synthetic vectors is +0.0855
    and −0.0237, below the inclusive `cosine_better_than_threshold` of 0.2, so the adapter correctly
    returned nothing. The deletion assertions before it had passed (10 matches before, none after).
    This was a test-design error, not an adapter defect. Fix (tests only, threshold and deletion
    assertions unchanged): after the deletion, all 10 Acme relations are absent and both survivors are
    present, by exact ID (`get_by_ids_strict`) with the expected `src_id`/`tgt_id`, and each survivor
    is retrieved by querying with its own synthetic vector. Run 2: **7 passed** in 17 s. The
    pytest output reports no API request counts. Taken together the passing tests show that, on this
    index: the index validation and `IndexModel` accessors work; the upsert and query LSN
    bookkeeping that the adapter requires (it refuses to claim success without it) works; delete by
    metadata filter with the `pp_reserved` live filter works; the barrier orders after the deletes and
    is hidden from results; namespaces are isolated; drop is scoped; and a new client sees flushed data
    while a crash loses only the buffer. Not individually asserted by the test output: the 404 on
    deleting a missing namespace, and whether Pinecone returns the LSN header on delete (item 14).
13. **Cleanup and index state.** The session cleanup always runs, deletes only the six generated
    `smoke<8 hex>` namespaces, verifies by listing, and fails the run otherwise; no failure was
    reported. Independently, before and after both runs the index was `Ready`, dense, 1024, cosine,
    deletion protection enabled, tags unchanged, same host, **0 vectors and no namespaces**. The
    index was never created, deleted or reconfigured by the tests. The gate was set only in the
    environment of the run command and is unset afterwards.
14. **Remaining limitations.** The private delete-LSN diagnostic
    (`test_pinecone_delete_lsn_diagnostic.py`) is deferred and unapproved; it would also need its
    gate renamed, because `POLICYPILOT_PINECONE_DELETE_LSN_DIAGNOSTIC` has the same prefix problem as
    the smoke gate. The production adapter keeps the public-SDK barrier and has no private-SDK
    dependency (D97). The smoke test used synthetic vectors, so retrieval quality, real embeddings,
    LightRAG indexing at scale, graph storage and `Pinecone` cost and rate behaviour under bulk load
    are not verified. Namespace and count comparisons are supplementary (eventually consistent).
    `lightrag` loads the working directory's `.env` into the process environment whenever it is
    imported, which production code may want to account for (not changed here). Verification:
    `scripts.check` 1332 passed, 10 skipped, 14 deselected, format, lint, types and tests PASS.

### Embedding model evaluation (branch `feat/embedding-eval-infrastructure`, worktree `C:\policypilot-embedding-eval`; commits `e462944`, `772dd60`, `b179a41`; merged into `main` with Task 17 by `27e16dd` and pushed; the branch and worktree are kept)

Experiment `5ac1b7964b465e7d` (frozen split 83 development / 34 held-out questions; plan in
`docs/EMBEDDING_MODEL_EVALUATION_PLAN.md`). Every figure below is read from artifacts under
`artifacts/embedding_eval/experiments/5ac1b7964b465e7d/` (`development_report/`, `confirmation/`,
`spend.jsonl`, `frozen_selection.json`) and from the stage previews, not from memory.

1. **Runs, in order.** Availability check (accepted, $0.0000069). First development run: stopped at
   the pre-registered derivation gate (large: min cosine 0.999975, norm error 3.38e-04, 1 ranking
   mismatch against a limit of 0); no scoring; $0.11121864 spent, 3,955 native large vectors cached.
   Plan revision 2 (user approval): candidate A requested directly with `dimensions=1024`; thresholds
   and candidates unchanged; approval `dev-rev2-20261209T155820Z`. Second development run completed
   (run `fe1060e3ca75`): 81 requests, 1,702,024 tokens, $0.12715504 (equal to the nominal estimate,
   no retries); the 3,955 native large vectors were reused and no earlier request was repeated; the
   first run had embedded almost nothing for the small model (3 synthetic vectors per identity).
2. **Derivation validation (20 samples).** Large: min cosine 0.999975, norm error 3.38e-04, 1 ranking
   mismatch, **failed** (reported, not hidden; candidate A is scored from direct API vectors).
   Small: 0.999996, 4.51e-04, 0 mismatches, passed (candidate B scored from locally derived vectors;
   its direct-request fallback was approved and not used).
3. **Development results** (n = 70 evaluable questions; Recall@10 / MRR@20 / nDCG@10 / version
   confusion@10): A large-1024 direct 0.614 / 0.393 / 0.338 / 0.074; B small-1024 derived 0.600 / 0.396
   / 0.339 / 0.066; C large-3072 0.614 / 0.410 / 0.354 / 0.071; D small-1536 0.614 / 0.391 / 0.340 /
   0.073. Paired Recall@10 differences (95% bootstrap, 1,000 resamples, seed 20261209, percentage
   points): B−A −1.4 [−10.0, +8.6]; C−A 0.0 [0.0, 0.0]; D−B +1.4 [0.0, +4.3]. Every Recall@20 is below
   0.85 (A 0.714), so embeddings alone are weak. The decision rule's verdict is **inconclusive**.
4. **Sensitivity.** Fully matched questions (n = 66): Recall@10 A 0.606, B 0.591, C 0.606, D 0.606;
   B−A −1.5 [−12.1, +9.1]. Exact and exact-plus-whitespace labels (n = 51): A 0.569, B 0.510, C 0.569,
   D 0.529; B−A −5.9 [−17.6, +5.9]. Strict labels (n = 69): A 0.580, B 0.565, C 0.565, D 0.580. No
   interval excludes zero.
5. **Selection (user decision, 2026-12-09).** Candidate A (`text-embedding-3-large`, 1024 dimensions
   requested directly, cosine) was selected as an **explicit engineering decision**, not as a result:
   there is **no statistically significant superiority over small**. Frozen with
   `frozen_selection.json` (execution hash `fec7256f…`, generation `direct`).
6. **Held-out confirmation (once, candidate A only; approval `conf-20261209T160706Z`).** 30 evaluable
   held-out questions (34 total; 2 unanswerable and 2 version-absent excluded), 1 request with 30
   question strings and 679 tokens, nothing else sent, cached direct chunk vectors reused (none
   re-embedded). Recall@10 0.667 (95% bootstrap [50.0, 83.3] points), Recall@20 0.767, MRR@20 0.317,
   nDCG@10 0.310, version confusion@10 0.067, document hit@10 0.900, version hit@10 0.800. Fully
   matched (n = 26): Recall@10 0.615, MRR@20 0.311, nDCG@10 0.289, confusion@10 0.058. The pre-registered
   criterion (a held-out Recall@10 more than 10 points below development triggers an investigation) is
   **satisfied**: held-out 0.667 versus development 0.614 (+5.2 points), `investigate` false. The claim
   is absolute for this configuration, not a model comparison.
7. **Cost.** Confirmation $0.00008827 (stage cap $0.01). Cumulative **$0.23846885** of the $1.00 cap
   (availability $0.0000069 + first development $0.11121864 + second development $0.12715504 +
   confirmation $0.00008827). Spend ledger and journal are the original ones.
8. **Experiment identity.** `direct_models` and `direct_fallback_models` are outside `config_hash` so
   the identity, ledger and cache stay the same. They are still bound: the approval carries
   `execution_config_hash` (refused on mismatch), the manifest and freeze record it and the
   per-candidate generation, and confirmation refuses a changed execution configuration (tests in
   `test_execution_config.py`, `test_direct_requests.py`).
9. **Verification.** `scripts.check` on `772dd60`: 1347 passed, 69 skipped, 6 deselected; format, lint,
   types and tests PASS. The second development run executed with the revision uncommitted (its
   manifest records `git_dirty: true`); confirmation ran from the clean committed tree. Nothing was
   merged or pushed, and Pinecone was not accessed.
10. **Limitations.** Small samples (70 development, 30 held-out questions; wide intervals; the
    held-out run is now spent and is not an independent set for later tuning); labels exist only where a
    quote matched the baseline text (19 development matches are markup-tier); the chunker is
    provisional and retrieval is embedding-only (no graph, keyword or temporal filter); the
    development run was not repeated and provider embeddings can vary between calls; the first
    development run's cost is included above; `recognized_only` OCR text and gold were not sent; the
    held-out exact-only subset (n = 23) was not computed by the confirmation stage; the hidden
    evaluation set may differ from the public one.
11. **Final Pinecone configuration (proposed, not applied).** Existing index `policypilot`: dense,
    cosine, serverless AWS `us-east-1`, deletion protection on, 1024 dimensions, tagged
    `policypilot_embedding_model=text-embedding-3-large` and `policypilot_embedding_dim=1024`;
    vectors requested from OpenAI `text-embedding-3-large` with `dimensions=1024` (not truncated
    locally); `POLICYPILOT_EMBEDDING_MODEL=text-embedding-3-large`. The index tags, the Pinecone
    smoke test and any indexing remain pending separate approval. *(Superseded after this section was written: the index was created and the seven live smoke tests passed; see Task 17, items 10–13.)*

### Task 18 — Graph and KV integration (completed; commit `8663a13` on `feat/graph-kv-integration`, `--no-ff` merge `c21db11` on `main`; pushed, CI run 48480380986 success)

Plan approved by the user (2026-12-09) with eight safeguards; decisions D107–D116. Native Neo4j
graph storage for LightRAG, a database guard that stops the module's own silent fallback, and
code-only (no LLM) lineage and regulation links that resolve against the version catalog. No
retrieval wiring, no bulk real-corpus indexing, no new infrastructure.

1. **The silent-fallback risk and the guard.** LightRAG 1.5.8's Neo4j storage reads its database
   name from `NEO4J_DATABASE`, defaulting to a name derived from its own internal namespace
   (`chunk_entity_relation` → `chunk-entity-relation`) when unset; on Community Edition, a missing
   database makes it attempt `CREATE DATABASE`, fail, and silently fall back to the server's
   default database — exactly the kind of fallback CLAUDE.md §2 forbids. `app/storage/
   lightrag_stores.py` adds `prepare_neo4j_environment` (sets `NEO4J_DATABASE` explicitly from
   `Settings`, refuses to start if `NEO4J_WORKSPACE` is already set in the environment, since that
   variable silently overrides the constructor's workspace too), `verify_graph_database` (one read
   against the configured database before LightRAG starts; a missing database is refused, never
   created, never retried against another database) and `assert_graph_bound` (confirms, after
   `initialize_storages()`, that the storage actually bound to the configured database rather than
   a fallback). New settings `NEO4J_DATABASE` (validated: 3–63 lowercase letters/digits/dots/
   dashes, starting with a letter — Neo4j's own naming rule), `POLICYPILOT_LIGHTRAG_DIR`,
   `POLICYPILOT_LIGHTRAG_WORKSPACE` (validated: lowercase letters/digits/underscore, starting with
   a letter; no path separator, so never a traversal risk).
2. **Reproduced live, without the guard.** An early draft of the PP*-exclusion live test (item 9)
   omitted `prepare_neo4j_environment`/`assert_graph_bound` and reproduced the exact failure the
   guard exists to prevent: the log shows `Database chunk-entity-relation ... not found`, `This
   Neo4j instance does not support creating databases ... Fallback to use the default database`,
   `Connected to None`. No exception was raised and the insert still reported success. This is
   empirical confirmation that the risk described in item 1 is real on this exact pinned version,
   not a theoretical reading of the source.
3. **`app/knowledge_graph/`, a new package:** `models.py` (`GraphLink`/`UnresolvedLink`, the three
   relations this task builds — `REPLACES`, `SUPERSEDES`, `CITES_REGULATION`; `RETIRED_BY` and
   `CHANGES_RULE` need release events and are deferred to the releases task — and `verify_link`,
   which re-checks a link's quote, offsets and canonical-text hash against the actual document
   before anything may trust it); `lineage.py` (reads a version's own "Document Control"
   `Replaces`/`Supersedes` table rows, resolves each named target against the catalog's known
   versions/documents, and reports anything else — an unparseable value, a self-reference, a
   target not in the catalog, non-quotable OCR text — as **unresolved**, never downgraded to a
   weaker link); `regulation_links.py` (finds "12 CFR 1005.11(c)", "§1026.13", "Regulation E",
   "12 CFR Part 1005" and the like, checked against the supplied `versions_index.csv`);
   `provenance.py` (traces a LightRAG entity/relationship to the `(doc_id, version)` keys that
   support it, reading only the dedicated chunk-tracking KV rows LightRAG maintains — never the
   merged entity/relation description text, per CLAUDE.md §5 — and flags when it must fall back to
   the graph node's own, possibly `max_source_ids_per_entity`-truncated, view); `lineage_store.py`
   (writes/reads/deletes this evidence in Neo4j under distinct `PP*` node labels, every node and
   edge carrying an explicit `workspace` property that every read, delete and drop filters on, so
   one workspace's lineage can never see, affect or be affected by another's — isolation by
   property, not by label alone, confirmed live with two workspaces using identically-valued
   keys). Writes are idempotent (`MERGE` keyed on a deterministic `claim_id`).
4. **Tests, written first.** Offline: `test_lightrag_stores.py` (12 cases: storage options, the
   database guard, a fake driver/session), `test_lineage_links.py` (24), `test_regulation_links.py`
   (18), `test_lineage_store.py` (10, Cypher construction against a fake driver — behavior is
   proven live), `test_lightrag_lifecycle.py` (9, a real LightRAG over `JsonKVStorage`/
   `JsonDocStatusStorage`/`NetworkXStorage`/`NanoVectorDBStorage` and a marker-based fake
   extraction LLM in `tests/unit/lightrag_fakes.py` — restart recovery, a crash left `PROCESSING`,
   identical text across two versions, `ainsert`'s content-hash dedup trap, deletion preserving a
   surviving version's entities/relationships/cache, provenance truncation). Corpus-dependent:
   `tests/integration/test_lineage_corpus.py` (3, builds its own catalog, never touches
   `p1-policypilot/`). Live (local Neo4j container only): `tests/integration/
   test_neo4j_graph_live.py` (7). 83 new tests in total.
5. **Real-corpus lineage and regulation link counts** (from `test_lineage_corpus.py`, exact and
   checked, not sampled): of the catalog's 338 versions, 336 have canonical text (2 are blocked
   identity collisions, D64). **Lineage:** 56 resolved links, 35 explicit "no predecessor"
   statements (`New`/`None`), 1 unresolved. **Regulation references:** 450 resolved links, 52
   unresolved, every one of them inside the 7 OCR-sourced (`recognized_only`) versions, consistent
   with D57. Zero `verify_link` failures across every resolved link.
6. **The one unresolved lineage reference is the known identity collision, proven live.**
   `DOP-210@v3`'s own text reads `Supersedes | DOP-210 v2 (2019-04-01)`, but `DOP-210@v2` is one of
   the two `blocked_identity_collision` versions from Task 13 (two files with different bytes both
   claiming that identity) and so has no canonical text and is not in the catalog's known
   versions. The extractor reports this unresolved, naming `DOP-210@v2` and the exact quote,
   rather than silently linking to the bare document `DOP-210` (safeguard 4).
7. **Live Neo4j verification** (local container, already running from Task 15; all 7 tests
   passed): the configured database (`neo4j`) verifies cleanly; a deliberately wrong database name
   fails with a named `GraphDatabaseError` and `SHOW DATABASES` afterward confirms it was never
   created (safeguard 1); two lineage workspaces using the *identical* source/target key strings
   stay fully isolated — deleting one's data via `delete_version`/`drop_workspace` never touches
   the other's (safeguard 2); a real LightRAG instance against the real container: insert two
   versions, "restart" with a fresh instance over the same workspace/database and read back
   identical data, trace a shared entity to both versions, delete one version, confirm the shared
   entity narrows to the survivor while the version-unique entity disappears (native Neo4j restart
   recovery, deletion and provenance — the task's own "Done" criterion).
8. **PP* exclusion from LightRAG's own graph queries, proven against a deliberate key collision**
   (safeguard 2 / item 9). A PP* lineage node whose `key` is the literal string `"Acme"` — the same
   string as a real LightRAG entity's `entity_id` in the same database — was written via
   `lineage_store.write_links`, and LightRAG's own `get_node`, `node_degree`, `edge_degree` and
   `get_all_labels` were compared before and after: byte-for-byte identical. This holds because
   `MERGE` matches Neo4j nodes by label *and* properties together; a `PPVersion`-labelled node can
   never be the same physical node as one carrying LightRAG's workspace label, regardless of a
   coincidentally equal property value. Verified by direct comparison, not by this argument alone.
9. **Three cleanup gaps found and fixed in the live test, not in production code.** LightRAG's
   `Neo4JStorage.drop()` deletes a workspace's nodes and edges but not the indexes it created for
   that label on `initialize()` — one range index on `entity_id`, one full-text index. Both were
   found left behind by the test's own first (failed) runs; the live tests now look them up by
   label via `SHOW INDEXES` (never by guessing a name) and drop them explicitly, and the test
   re-verifies afterward that none remain. A third gap (D116, found during user review): the
   restart-recovery test originally cleaned up only inside its second ("restart") LightRAG
   instance's `finally`, so a failure before that second instance was ever built — for example
   inside the first instance's own work — would have left data behind. Fixed to one outer
   `try`/`finally` keyed only on the test's randomly generated label, and proven by deliberately
   injecting a failure before the second instance was built: 0 nodes and 0 indexes remained
   afterward, then the injection was reverted byte-for-byte (diffed against a backup) and the test
   re-confirmed green. Independently confirmed after every run (including the injected-failure
   run): 0 nodes, only Neo4j's two permanent system `LOOKUP` indexes remain, databases still only
   `neo4j`/`system`, container unchanged and healthy.
10. **Confirmed, empirically, against the pinned LightRAG implementation (safeguard 3):** two
    document-versions with byte-identical text get distinct chunk ids and distinct `full_docs`
    rows when inserted with `ainsert_custom_chunks` (chunk ids hash `(doc_key, content)`), and each
    is independently traceable by `entity_provenance`/`relation_provenance`. Plain `ainsert`
    deduplicates by content hash **across the whole batch, regardless of distinct explicit
    `ids`**: a second version with the same text as an already-processed one is silently recorded
    as a `FAILED`, `dup-*` entry and is **never processed** — confirmed with a dedicated regression
    test. **Future ingestion work must use `ainsert_custom_chunks` (or an equivalent
    per-document-scoped insert), never plain `ainsert`, for document-version identities, because
    two versions of a document can legitimately share identical text** (an unchanged section
    carried forward, for example).
11. **The LLM-response cache's identity is narrower than chunk identity (safeguard 5/6, a
    documented limitation, not a defect).** A chunk's id is scoped to `(doc_key, content)` and so
    differs between two versions even when their text is identical, but LightRAG's extraction
    *cache* key is derived from the extraction **prompt** — the chunk's content alone — so two
    versions with byte-identical text share one cache entry (confirmed: both versions' `llm_cache_
    list` name the identical key). Deleting one such version with `delete_llm_cache=True` (never
    the default) can therefore evict that shared cache entry even though the surviving version's
    own `text_chunks` row still lists it — confirmed and asserted by a dedicated test. The
    surviving version's actual stored entities, relationships, graph edges and vectors are
    unaffected either way, by direct assertion, in both this test and the general deletion test.
    **Future ingestion work must keep the default `delete_llm_cache=False` unless it first
    confirms no surviving version shares the exact text of the version being deleted.**
12. **Shared relationships, not just shared entities, survive a deletion with provenance intact**
    (point 3 of the user's follow-up review): two versions both supporting the relationship
    `Acme→Ledger` — deleting one leaves the edge in the graph and narrows `relation_provenance` to
    exactly the surviving version, never losing the edge and never still naming the deleted
    version. Document-status rows are removed on deletion too: `doc_status.get_by_id` for the
    deleted version returns `None` afterward, confirmed for both an `ainsert_custom_chunks`
    document and the shared-relationship case.
13. **Verification:** `scripts.check` all 4 PASS, **1806 passed**, 11 skipped, 21 deselected
    (`live`/`ocr`); the 7 live Neo4j tests pass locally; the corpus-dependent lineage test passes
    against the real reference corpus (~64 s to build its own catalog). `ruff format`, `ruff check`
    and `mypy app scripts` (strict) all pass.
14. **Not in this task:** retrieval or indexing wiring, bulk real-corpus indexing into LightRAG,
    `RETIRED_BY`/`CHANGES_RULE` edges (need release events), a change-feed processor, a CLI.
    Pinecone was not exercised here (Task 17's own concern; the offline lifecycle tests use
    `NetworkXStorage`/`NanoVectorDBStorage` instead, a user-approved decision to keep the two
    tasks' claims separable). `app/knowledge_graph/lineage_store.py` has no offline *behavioral*
    test (only query construction against a fake driver); its correctness rests on the live run.

### Task 19 — Small-sample LightRAG indexing (completed; commit `1d51ecf` on `feat/sample-indexing`, `--no-ff` merge `d93c45e`; CI corrections merged as `9cde090` and `df364d8`; CI run 48753214305 success)

Scope approved by the user: index exactly two real document versions, `CPS-SOP-211@v1` (12 chunks)
and `CPS-SOP-211@v2` (14 chunks), through LightRAG with the production stores (JSON KV and
doc-status, Neo4j graph, the custom Pinecone adapter), chat model `gpt-6.1-terra` (verified price
$1.00 / $5.00 per million input / output tokens), embeddings `text-embedding-3-large` at 1024
dimensions, chunk target 1500 characters with 150 overlap, `entity_extract_max_gleaning=0`, SDK
retries disabled (`max_retries=0`). Cumulative paid cap: $1.00 (raised from $0.50 by the user).
Decisions D117–D124. No full-corpus indexing, no model change, no Task 20.

1. **New code (committed in `1d51ecf`; it was untracked when first written).** `app/ingestion/chunking.py` (structure-aware chunking and
   `config_fingerprint`), `app/ingestion/sample_indexing.py` (plan, `decide_action`, `index_version`,
   manifest), `app/retrieval/openai_models.py` (price tables, `RunBudget`, cumulative JSONL usage
   ledger, budget-gated embedding and chat functions, availability probe),
   `app/retrieval/lightrag_app.py` (`build_sample_lightrag`, `llm_cache_identity_name`),
   `scripts/ingest.py` (`--dry-run` default, `--check-availability`, `--execute`), and tests
   (`test_chunking`, `test_sample_indexing`, `test_ingest_cli`, `test_lightrag_app`,
   `test_openai_models`, `test_openai_wrapper_lightrag_integration`,
   `test_production_evaluation_boundary`, a live-marked `test_task19_workspace_live`, and a small
   change to `tests/unit/lightrag_fakes.py`).
2. **The first real run was not acceptable.** The original execution (workspace `task19sample`,
   2026-12-10) reported both documents `processed`, but the chat wrapper had accepted incomplete
   extraction responses (it did not reject `finish_reason == "length"`, and nothing required the
   completion delimiter). The result was a near-empty graph (pre-reindex snapshot: Pinecone 26 chunk /
   19 entity / 11 relationship vectors; Neo4j 19 nodes / 10 relationships; `v2` with no entities). The
   user rejected it and approved five corrections: reject `length` even with non-empty text;
   require `<|COMPLETE|>` on extraction calls only; an incomplete extraction can never yield
   `processed` or a manifest entry (proved through the real LightRAG insert path with fakes);
   extend `config_fingerprint` with the generation settings; account cached tokens separately and
   conservatively.
3. **Three paid pilots (two chunks each, no storage writes).** `reasoning_effort="low"` with 1500
   output tokens failed: the model spent all 1500 on reasoning and produced no visible text
   (`low` did not reduce reasoning). `reasoning_effort="none"` with 1500 truncated. `none` with 3000
   passed: `v1` chunk 0 used 1717 output tokens (19 entities / 20 relations), `v2` chunk 0 used 2165
   (23 / 26). One earlier pilot request timed out client-side with no response and no usage record;
   it was reconciled into the ledger as an unsettled reservation of $0.009934 (never dropped).
4. **A destructive controlled reindex failed and was not repeated.** Re-indexing `v1` in
   `task19sample` with `none`/3000 truncated on one chunk (3000 of 3000 output tokens, 0 reasoning),
   raised, and left the workspace in a failed state: `v1` `failed` with 12 stored text-chunk rows
   and no vectors, entities or relations; `v2` untouched. That state is preserved as found, together
   with `artifacts/task19/pre_reindex_snapshot_2026-12-10/`. The old incomplete `v1` data was not
   restored. The truncated chunk is **position 1** (`chunk-7f4ef0c2…`); LightRAG's "Chunk 4 of 12"
   log label is completion order, not position, and an early plan to flag position 3 was a
   mislabel, caught before the final run.
5. **Adaptive extraction (user-approved).** Base 3000 completion tokens, `reasoning_effort="none"`.
   One budget-gated retry at 6000 tokens only when `finish_reason == "length"`; a chunk declared
   known-large (`--known-large-chunk CPS-SOP-211@v1:1`) is sent directly at 6000; no further
   escalation; a second failure raises and stops. The policy is part of `config_fingerprint`.
6. **Isolated workspace and verified cache seeding.** The final run used a new workspace
   `task19samplev2`; `task19sample` was neither wiped nor deleted from. Three extraction responses
   from the earlier run (`v1` positions 0, 2, 3; cached before the truncation) were reused only
   after verification: each key was reproduced exactly from its stored prompt and the old identity,
   each prompt embeds the exact catalog chunk text, and the ledger shows `gpt-6.1-terra`,
   `finish_reason=stop`, 0 reasoning tokens for those three calls. They were then migrated to the
   corrected cache identity (D121). Only `task19samplev2`'s cache file was rewritten.
7. **Interrupted execution and resume.** The execution was killed at a session boundary after `v1`
   completed and while `v2` was in progress (`v2` left `processing` with LightRAG's custom-chunk
   journal). A defect was found and fixed (D123): the resume branch used the generic pipeline, which
   would not use our chunks. Four unsettled worst-case reservations ($0.017443 each) were recorded
   for requests that may have been in flight. The continuation skipped `v1` (its `indexed_at`
   unchanged) and completed `v2`.
8. **Final results (`task19samplev2`).** Both documents `processed` (12 and 14 chunks). Every chat call of the final execution
   and continuation ended `stop` (33 calls, 0 reasoning tokens), so no 6000-token fallback retry was
   needed; the one output above 3000 (3064 tokens) is the known-large chunk sent directly at
   6000. All 26 chunks have a stored extraction ending in `<|COMPLETE|>` (the 7 other cache entries are
   description summaries). Storage: 26 chunk vectors; 275 entities and 395 relationships, identical
   in Pinecone, Neo4j and the JSON KV rows (the reserved `__pp_barrier__` record excluded).
   Entity provenance: 175 shared, 49 `v1`-only, 51 `v2`-only. Relationship provenance: 130
   `v1`-only, 151 `v2`-only, 114 shared; no relationship cites a missing chunk or endpoint, every cited
   chunk is attributed to both endpoint entities, and the KV `relation_chunks` mapping equals Neo4j
   for all 395. 381 relationships have both endpoint names in the cited chunk's stored extraction; the
   other 14 all involve the entity `CPS-SOP-211 - Provisional Credit` and match once punctuation is
   ignored (read as a punctuation difference in the entity name; the exact characters were not
   inspected). Stored chunk text equals the chunker output and is verbatim in the canonical text.
9. **Retrieval and idempotency.** Two fresh-embedding queries, one aimed at each version, returned the
   expected chunk within the top 5 (`v1` position 6 at rank 1; `v2` position 10 at rank 2), with
   text verbatim in the matching version only. A real idempotent re-run of the identical command on
   the completed documents left `manifest_v2.json` byte-identical and made no extraction or
   embedding call.
10. **Cost (from `artifacts/task19/usage.jsonl`, 241 records).** Cumulative **$0.79547939** of $1.00
    (remaining $0.20452061): actual billed $0.71577339 plus five unsettled reservations of
    $0.0797 counted at their estimates ($0.009934 + 4 × $0.017443).

    | Phase | Records | Cost |
    |:--|:--|:--|
    | Earlier work: availability checks, the first run, pilots, the failed reindex | 0–96 | $0.41667139 (incl. the $0.009934 reservation) |
    | Final execution, killed mid-`v2` | 97–160 | $0.14127487 |
    | Four unsettled in-flight reservations | 161–164 | $0.06977200 |
    | Continuation (probe, `v2` completion) | 165–237 | $0.16771851 |
    | Idempotency re-run probe and two retrieval-query embeddings | 238–240 | $0.00004262 |
11. **Not in this task:** retrieval orchestration, answering, normalization (Task 11), release
    application, further documents, any change to the model or the chunking.

### Task 20 — Initial ingestion orchestration, offline (completed; commit `ca558c0` on `feat/initial-ingestion-orchestration`, `--no-ff` merge `ee080da`; pushed, CI run 48760977352 success)

Scope approved by the user (decisions 1–3 and corrections): offline orchestration only; Task 11
stays mandatory before full-corpus retrieval indexing; no paid call, no full-corpus indexing, no
sample rerun with a probe; failed-version retries only with `--retry-failed`. Task 19's chunking,
extraction, cache, storage adapters and budget code are reused unchanged. No new module and no new
test file were added.

1. **`app/ingestion/catalog_build.py`:** `plan_reference_documents` (extracted from
   `build_catalog`, so the build and the check derive their digests from the same code);
   `classify_version`/`select_versions` (`INDEXABLE_CONFIRMED`, `INDEXABLE_PROVISIONAL`,
   `BLOCKED_COLLISION`, `NO_TEXT`, `NO_QUOTABLE_TEXT`); `corpus_readiness`, which re-parses the whole
   corpus offline and reconciles **files** and **versions** independently (and checks that they meet
   only at the explicit file-to-version link); `catalog_baseline_digests`.
2. **`app/ingestion/sample_indexing.py`:** atomic `save_manifest` (same-directory temporary file,
   fsync, `os.replace`); an append-only fsynced JSONL journal that tolerates one torn final line;
   `index_versions`, the failure-isolating loop over the unchanged `index_version`; `decide_action`
   gained `retry_failed`; `compute_plan_hash`.
3. **`scripts/ingest.py`:** `--validate`, `--all` (dry-run), `--include-provisional`, `--retry-failed`,
   `--journal-path`, `--report-path`, `--readiness-path`, `--calibration-manifest`, `--approve-plan`;
   the dry run gained the adaptive worst case, an empirical cost reference and a plan hash; `--all
   --execute` is refused. The Task 19 flags, manifest format, workspaces and usage ledger are unchanged
   (the existing end-to-end fake-execute test passes untouched).
4. **Real corpus, `--validate` (about 65 s; `artifacts/ingest/readiness.json`, digest
   `f1822d20…193cf`):** `ok`, `reconciled`, `parsers_clean`, baseline digests equal a fresh parse.
   *Files:* 364 discovered = 364 in the catalog; 0 only on disk, 0 only in the catalog, 0 hash or text
   mismatches; 357 `parsed_text` + 7 `ocr_only`; **0 failed, 0 unsupported, 0 empty**; identity
   338 resolved, 4 collision, 21 unresolved (20 emails + 1), 1 ambiguous path; 342 linked to a version
   and 22 unversioned; 2 identical-content groups (2 extra files). *Versions:* 338 = 218
   indexable-confirmed + 111 indexable-provisional + 2 blocked collisions (`DOP-210@v2`, `DOP-211@v2`)
   + 7 OCR-only without quotable text; 342 locations over 338 versions (4 have more than one); 0
   partially excluded OCR versions; 2403 + 524 = 2927 chunks, 0 not verbatim.
5. **Dry run (`--all`, Task 19 extraction settings, offline):** default selection **218 confirmed
   versions, 2403 chunks**; with `--include-provisional` 329 versions, 2927 chunks. Worst-case
   ceiling (adaptive policy: every chunk truncates at 3000 and is retried at 6000, both billed):
   **$119.86** (confirmed) and **$145.97** (with provisional); both exceed the $1.00 cap. Empirical
   reference (cumulative ledger $0.79547939 ÷ the 26 chunks of the accepted sample = $0.030595 per
   chunk): **$73.52** (2403 chunks) and **$89.55** (2927 chunks); the user's $0.03 × 2927 = $87.81.
   The legacy "expected" figure ($14.80 / $18.02) is a quarter-of-the-allowance heuristic that
   understates what Task 19 observed; it is now labelled as such. Entity and relationship embeddings
   are an assumption and merge summarization is excluded (`merge_summarization_risk`). Plan hashes
   `e4f40d2f…1643f0` (confirmed) and `955efeca…1546d` (with provisional).
6. **Sample rerun, offline from existing records:** planning `CPS-SOP-211@v1`/`@v2` from the real
   catalog with the accepted Task 19 settings reproduces `manifest_v2.json` exactly (12 and 14 chunks,
   same content hash, same configuration fingerprint), so `decide_action` returns `skip`. The
   idempotent rerun and the recovery paths are proven with fakes (`test_sample_indexing.py`).
7. **Status:** the offline orchestration (readiness, `--all` planning, journaled failure-isolating execution
   of named versions) is implemented. **Full-corpus execution remains disabled** pending Task 11, a
   compatibility verification and a separate budget approval (D128).
8. **Not done:** any paid call, availability probe, extraction pilot or model evaluation; full-corpus
   indexing; Task 11; commit, merge, push; Task 21.

### Task 21 — Evidence retrieval, as-of enforcement and conflict resolution (completed; four feature commits `ae11a95`, `b8658f6`, `a527725`, `e274de5` and documentation commit `99645ef` on `feat/evidence-retrieval`, `--no-ff` merge `5753cca`; pushed, CI run 48791950197 success)

Scope approved by the user with twelve conditions: injected lifecycle facts reusing the existing
eligibility engine (missing or unresolved eligibility fails closed); authority, scope and explicit
overrides accepted as structured input with no hard-coded hierarchy; a five-step conflict sequence;
bounded adaptive over-fetching and bounded graph traversal; `recognized_only` OCR never answer
evidence; no paid call and no live database change; no gold answers. Decisions D129–D139. Baseline
lifecycle derivation, release application, claim extraction, the agent and answer generation stay
outside this task.

1. **Slice 1 — vector evidence** (`app/retrieval/models.py`, `canonical.py`, `vector.py`). A candidate
   is a pointer into canonical text: version identity, chunk id, verbatim text, score, `quotable`,
   and a position. The chunk store's copy of the text is used only to *locate*; records with a
   malformed id or text, a bad or unknown version, or text absent from the canonical version are
   dropped and reported (`DropReason`).
2. **Slice 2 — graph-linked evidence** (`graph.py`). Seed entities by name; a breadth-first walk
   bounded by hops (0–5, default 2), neighbours per entity (default 5), entities visited (default 50)
   and chunks returned (default 50); each limit that cut the walk is reported. Entities and relations
   resolve to chunks only through LightRAG's chunk-tracking rows (the graph's own truncated
   `source_id` is a counted fallback). No `content` or description field is read anywhere.
3. **Slice 3 — as-of enforcement** (`eligible.py`). A pure filter over injected
   `EligibilityDecision`s. Over-fetching widens k, k×growth, … up to `max_fetch` (default 200, at most
   1000) and ends `enough`, `store_exhausted` or `search_limit_reached`. `build_answer_context` is the
   only constructor of answer context and filters internally.
4. **Slice 4 — conflict resolution** (`conflicts.py`). Steps: canonical evidence, temporal and
   checkpoint eligibility, same rule and applicable scope, established authority and authorized
   explicit overrides, resolve only when supported else abstain (`UNRESOLVED_CONFLICT`; no surviving
   claim gives `MISSING_EVIDENCE`).
5. **Review corrections (made after the first implementation, test-first).** (a) Repeated text was
   being assigned its first occurrence as if verified: the position is now unverified (`start`,
   `end`, `locator` are `None`; every occurrence up to 20 is listed; `quotable` is the weakest over
   all occurrences). (b) Decisions were checked only against `as_of`: they are now checked against the
   checkpoint, the requested date and the key they are filed under, in all of slices 3 and 4.
   (c) Adaptive widening re-embedded the question every round: `query_embedding` is now passed
   through. (d) Overrides gained a scope-coverage rule (an override narrower than the claim it overrides is ignored as `scope_not_covered`), after the user accepted equal-rank overrides only under that and the other conditions in D137. (e) A tracked chunk missing from the chunk store was reported as malformed: it now has its
   own reason (`CHUNK_NOT_FOUND`). Structural tests were added so that answer context has no score,
   graph path or description field, and that graph descriptions never reach it.
6. **Commits, in dependency order** (`feat/evidence-retrieval`; each commit was extracted with
   `git archive` into a scratch directory and checked there; `models.py` is split between commits 1 and 2):

   | # | Message | Files | Applicable checks on its own snapshot |
   |:--|:--|:--|:--|
   | 1 | `feat: retrieve vector evidence` | `app/retrieval/models.py` (without `GraphRetrievalResult` and `CHUNK_NOT_FOUND`), `canonical.py`, `vector.py`, `tests/unit/test_retrieval_vector.py` | format, lint, strict types pass; 30 tests pass (`ae11a95`) |
   | 2 | `feat: retrieve graph-linked evidence` | the rest of `models.py`, `graph.py`, `tests/unit/test_retrieval_graph.py` | pass; 49 tests (`b8658f6`) |
   | 3 | `feat: enforce as-of retrieval` | `eligible.py`, `tests/unit/test_retrieval_eligibility.py`, `tests/regression/test_retrieval_temporal_leakage.py` | pass; 89 tests (`a527725`) |
   | 4 | `feat: resolve policy conflicts with evidence` | `conflicts.py`, `tests/unit/test_retrieval_conflicts.py` (imports `Gate` and `validate_decisions` from slice 3) | pass; 117 tests (`e274de5`) |

   The documentation update (this section) is a fifth, separate commit.
7. **Not done:** any live test, paid call or Pinecone/Neo4j run; the section 10 focused evaluations
   (`scripts.run_evaluation` and `scripts.ask` do not exist); baseline lifecycle derivation; claim
   extraction; any further task. All documented limitations (items 58–67) are unchanged by the merge.

### Phase 5 — Deterministic tools (completed; commits `57be752`, `843e914`, `403609d` on `feat/deterministic-tools`, `--no-ff` merge `d11d308`; pushed, CI run 48946031232 success)

Scope approved by the user as three slices, with corrections on SQL security, personal-data
minimisation, Regulation E exceptions, Regulation Z billing cycles and version-specific limits, and a
later review of date fixtures, business-day labelling and the prompt boundary. Code only: no model
call, no paid call, no live request. "Phase 5" is the user's name for this work; it is not mapped to a
task number here. Decisions D140–D150.

1. **Safe case-database queries** (`app/tools/case_db.py`, `case_schema.py`, `case_models.py`):
   read-only connection, table, column and function allowlist, authorizer, compiled-plan check, row
   and time limits, typed lookups, a restricted `run_select`.
2. **Case deadlines** (`deadlines.py`, `business_days.py`, `deadline_rules.py`, `deadline_models.py`,
   `prompt_boundary.py`): Regulation E and Z obligations from stored case facts and actual statement
   cycles; bank targets separate from legal limits; the only route for case data into a prompt.
3. **Regulation evidence** (`regulations.py`, `verified_rules.py`, `live_regulations.py`,
   `regulation_retrieval.py`): integrity-checked local versions, pinned rule constants, and an eCFR and
   Federal Register client that is off unless authorised.

Four new settings (in `.env.example`): `POLICYPILOT_CASE_DB_MAX_ROWS`,
`POLICYPILOT_CASE_DB_TIMEOUT_SECONDS`, `POLICYPILOT_ALLOW_LIVE_REGULATION_APIS` (default `false`),
`POLICYPILOT_REGULATION_CACHE_DIR`. No dependency change.

**Defects found and fixed before commit:** (a) SQLite does not report `USING` or `NATURAL` join
columns to the authorizer, so a personal value could be matched and inferred from a row count; the
compiled plan is now checked (D140). (b) Several deadline test fixtures had impossible date order
(a transfer after the notice or after the statement showing it) and the engine accepted it; fixtures
were corrected and the engine now refuses such records (D150). (c) Stored `notice_type` text was
copied into an assessment note.

### Baseline lifecycle pilot — CPS-SOP-211 v1/v2 only (completed; commit `07db1d2` on `feat/baseline-lifecycle`, `--no-ff` merge `47c4490`)

**Scope: the `CPS-SOP-211` document family, versions 1 and 2, and nothing else.** No other family has
been derived or checked. Approved with three conditions: the open end only after checking the whole
baseline inventory; a start only where document and registry agree; only the Document Control
"Supersedes" format. Decisions D151–D154.

`app/lifecycle/baseline.py` reads the version catalog (queries only) and produces the lifecycle facts
that `app.lifecycle.eligibility` already understands, with findings that give the reason for every
boundary or gap. Nothing is persisted and no production code calls it.

| Result at the baseline checkpoint | Evidence |
|:--|:--|
| v1 is in force on `[2023-06-05, 2025-01-15)` | Start: registry and document agree. End: v2's row `Supersedes: CPS-SOP-211 v1.0 dated 2023-06-05` |
| v2 is in force from 2025-01-15, end open | Start: registry and document agree. Open end: 364 baseline files examined, none unread; three statements dismissed; no unresolved one |
| Release 1's v3 is not visible | The baseline checkpoint holds no release event (a query dated 2026-12-01 returns v2) |

**The real-corpus test skips in CI** (`tests/integration/test_lifecycle_baseline_corpus.py`, 14 tests):
it needs the reference corpus and the OCR transcripts, neither of which CI has. CI runs the synthetic
unit tests (`tests/unit/test_lifecycle_baseline.py`, 51 tests), one of which builds a small real catalog.
The real dates above are therefore verified locally only.

### Phase 6 — Agent and answers, first slice (commits `a4d1bd8`, `8cb0a5b`, `8d4ef32`, `d941caa`, `eb425f9` on `feat/agent-answers`, `--no-ff` merge `aa4ed5b`)

Scope approved by the user with these conditions: real document answers limited to `CPS-SOP-211`
v1/v2; rules-based routing; LangGraph added with `uv add langgraph`; a multi-tool case-compliance
fixture; the model selects evidence spans and code copies the quotes; matching dates and numbers is
not proof, with a right-number/wrong-obligation regression test. Decisions D155–D161.

One path, `app.agent.runtime.answer_question(AskRequest, services, today=...)`, used by
`scripts/ask.py` and intended for the API and evaluation runner. LangGraph: plan → refuse | case |
deadline (no model), or regulation | documents → select (bounded retries) → validate.

| Route | Evidence | State |
|:--|:--|:--|
| Deadline | case SQL (notice date) → deadline calculator → pinned regulation paragraph copied by code | Run offline on supplied data |
| Case | allowlisted case fields | Run offline on supplied data |
| Refusal | action, personal-data, aggregate and multi-case requests | Run offline |
| Regulation | dated local text; model selects paragraphs | Fixtures with a fake model; one paid smoke test passed (below) |
| Document | eligible chunks of the Task 19 sample; model selects sentences | Fixtures with fakes; one paid and live smoke test passed (below) |

Without `--allow-paid` no paid or live call is made, whatever the settings hold.

**Defects found by running the supplied data and fixed test-first:** deadline notes were truncated
mid-sentence; "deadlines" (plural) routed to the plain case lookup; a Regulation E quote ended at
"if:" without its (A)/(B) exceptions; "resolution" silently dropped the billing-resolution step,
with nothing saying a step had been left out.

**Not done:** focused evaluations (`scripts.run_evaluation` does not exist); paid and live smoke
runs; aggregate database questions; bank targets combined with legal limits; authority resolution;
graph retrieval; the API endpoint.

### Phase 7 — Change releases (commits `35bbce0`, `a167795`, `12bdca7` on `feat/change-releases`, `--no-ff` merge `076d547`; pushed, CI run 49072743788 success)

Scope approved by the user: staged states with atomic publication, offline and local indexes only,
no paid or live call, and three defaults (D166, D167, D168). Decisions D164–D170.

1. **`scripts/apply_changes.py`** applies one release. **`app/lifecycle/releases.py`** checks the
   whole release first (schema, paths, payload SHA-256, unique event IDs); **`apply.py`** stages,
   records, indexes and publishes; **`release_facts.py`** turns baseline evidence plus release
   events into the facts `app.lifecycle.eligibility` already reads; **`release_index.py`** adds and
   purges versions in a LightRAG index.
2. **A state** is `release_N/` with `state.sqlite` (catalog schema 2: `releases` and
   `release_events` added to the copy), `report.json` and optionally `index/`. The baseline catalog
   stays schema 1 and is only read.
3. **Baseline derivation** now reads only what the baseline event recorded, so it gives the same
   facts inside a release state. It is derived only for the families a release touches.
4. **Not done:** a production (Pinecone/Neo4j) index of release content; Neo4j lineage edges
   (`RETIRED_BY`, `CHANGES_RULE`, `supersedes`) for releases; `scripts.ask`, the API and evaluation
   reading a release state; `submission/changes_applied.md`; the CLAUDE.md section 9 starter-state
   text.

### Phase 8, slice 1 — evaluation scoring and runner (commit `2aa3cf9` on `feat/evaluation-scoring`, `--no-ff` merge `4d71115`; pushed, CI run 49078945703 success)

| Item | State |
|:--|:--|
| Evaluation infrastructure (runner, scorer, reports, offline tests) | **complete** |
| AI evaluation of the system (paid retrieval and generation runs) | **not run** |
| Official checkpoints `baseline`, `release_1..3` | **not run**; refused until the blockers below are fixed |
| Answer accuracy | **unknown**: no answered question has been judged |

Scope approved by the user: scoring and runner only, offline; no paid call, ingestion or change of
architecture. Decisions D171–D175.

1. **`scripts/run_evaluation.py`** runs the public questions through `answer_question`.
   **`app/evaluation/`** adds `runner.py` (selection, state gates, outcomes, usage, latency),
   `scoring.py`, `gold.py` (answers, read only after the run), `records.py` and `reporting.py`
   (metrics by type, comparison of runs, review sheet).
2. **Production changes, no behaviour change:** `runtime.py` and `graph.py` name three failure
   messages so a failed tool or model is not scored as a refusal; `SettingsServices` takes the
   usage-log path.
3. **Scorer corrected before any result was reported:** the question file writes `1005.11(c)(2)`,
   the application `12 CFR 1005.11(c)(2)`; every reference was first counted as wrong.

**First development results** (no model call; development split; not a system score):

| Measure | `database` (5) | All types (83) |
|:--|:--|:--|
| Ran / not run (needs a paid call) | 5 / 0 | 6 / 77 |
| Judged correct or incorrect | 0 (5 unverified) | 0 (5 unverified, 1 incorrect refusal) |
| Expected case tool used | 5 of 5 | 5 of 5 |
| Every expected figure present (hint only) | 0 of 5 | 0 of 5 |
| Regulation references equal | 1 of 5 | 1 of 5 |
| Expected document cited | 0 of 5 | 0 of 6 |

**Observed answer gaps** (development questions, not yet fixed): the answers omit the elapsed
business-day count and the statement date; they give no direct yes or no; provisional-credit
answers say `compliance undetermined` where the expected answer decides (no verified operating
calendar); regulation references often sit one paragraph level deeper than expected; no
procedure is cited. None of these is fixed in this slice.

**Remaining integration blockers.** Official checkpoints are refused until these are done:

| Blocker | Effect |
|:--|:--|
| Task 11 (normalization and fingerprinting): **done** after this phase, see Task 11 below | no longer a blocker |
| Lifecycle facts exist only for `CPS-SOP-211` and families a release touches | other versions are excluded from retrieval |
| Full-corpus `--all --execute` is not wired and needs a budget above the $1.00 cap | 77 of 83 development questions cannot run; 109 of 117 use the document route, which holds two versions |
| `scripts.ask` and the runner read the baseline only; no index of release content | `release_1..3` cannot be measured |
| Deadline questions without a case number take the document route (all 8 `deadline_calc`) | the calculator is never called for them |

**Limits of the scorer.** Correctness and quote support need a person (`review.csv`, development
questions only, so held-out answers stay unverified); `key_facts` is a hint; temporal leakage,
retrieval Recall@k/MRR/nDCG, Pinecone read units and provider billing are not measured; a paid
run's estimate is not a guaranteed bound.

**Verification (2026-12-13, Windows, on the branch's working tree):** `uv run --locked python -m
scripts.check` completed in one run: format, lint, strict types and tests pass; **2760 passed,
11 skipped, 23 deselected** (live and `ocr`), one known FastAPI `DeprecationWarning`, about 32
minutes. Not run: Linux CI, live and `ocr` tests, any paid call or paid evaluation.

### Task 11 — Text normalization and fingerprinting (completed; commit `c0b04dc` on `feat/normalize-fingerprint`, `--no-ff` merge `325683d`; pushed, CI run 49093748009 success)

Original requirement: SHA-256 integrity, aliases retained, exact quote provenance preserved.
Approved with safeguards: canonical text stays authoritative for retrieval, embeddings and
citations. Decisions D176–D179.

1. **`app/ingestion/normalization.py`** (rules `nfc-typography/1`): a view with a map back to the
   canonical text, an independent content check and `fingerprint` (file bytes, canonical text,
   normalized text, rules version).
2. **Readiness** (`scripts.ingest --validate`) fingerprints every baseline file and lists duplicate
   candidates with every path and version. `--all` recomputes this and refuses a report that is
   missing, malformed, from other rules, failing or stale.
3. **Gate:** `NORMALIZATION_READY = True`. Full-corpus `--all --execute` still raises
   `NotImplementedError`; wiring and budget need separate approval. A readiness report written
   before this task is refused until `--validate` is run again.
4. **Not changed:** canonical text, parsers, catalog schema, chunking, embeddings, LightRAG,
   Pinecone, Neo4j, lifecycle, metadata reconciliation.

**Measured on the stored catalog** (read-only): 364 files (docx 159, eml 20, html 98, pdf 66
including 7 unverified OCR, pptx 8, xlsx 13); 320 views differ from their canonical text; no
content-check failure; every view character maps back in order; no visible character is lost;
48,042 blocks map out and back inside their own span. **4 duplicate-candidate groups**, all with
identical canonical text already, so normalization found no additional candidate:

| Version | Files differ in bytes |
|:--|:--|
| `JA-121@v1` (two paths), `POL-001@v3` (two paths) | no |
| `DOP-210@v2`, `DOP-211@v2` (the blocked identity collisions) | yes |

The two collision pairs have identical **extracted** text. That does not show the files are the
same (parsers skip comments, notes and text boxes) and resolves nothing: both stay blocked.

**Quote-formatting item** (development citations only, counts): 103 of 134 exact, 0 found only
after normalization, 22 not found, 9 cite a version with no usable text. The gap is not
typography; no rule was tuned to it.

**Verification (2026-12-13, Windows, uncommitted tree, run one at a time):**

| Check | Result |
|:--|:--|
| `tests/integration/test_normalization_corpus.py` | 5 passed, all 364 files |
| `tests/integration/test_catalog_corpus.py` | 14 passed |
| `scripts.build_catalog` | `unchanged`; catalog file hash identical |
| `scripts.ingest --validate` | `ok`; 364 files fingerprinted, no normalization failure, 4 candidate groups; chunks 2,403 confirmed and 524 provisional, as before |
| Format, lint, strict types | pass |
| `pytest -m "not live and not ocr"` | **2,811 passed, 11 skipped, 0 failed** of 2,822 selected (23 deselected) |

The full gate was run as its four parts, not as one `scripts.check` command: the machine was
critically low on memory (a first attempt at the corpus tests was stopped by the harness). The tests
ran as 10 non-overlapping batches covering all 136 files, each in a fresh process. Skips: 9 API
tests (Windows), 1 tokenizer vocabulary absent, 1 symbolic link not permitted. Not run: Linux CI,
live and `ocr` tests, the `--all --dry-run` against the new report, any paid call.

**After merge:** on `main`, format, lint and strict types pass and 202 affected unit and regression
tests pass; the full suite was not repeated (tree identical to the branch). CI run
[49093748009](https://github.com/Manoj10041996/policypilot-project/actions/runs/49093748009) on
`325683d` (Ubuntu): **success**, first attempt, 2,716 passed, 106 skipped, 23 deselected; format,
lint, types pass. pages-build-deployment run 49093746855 success. CI has no reference corpus, so the
corpus checks above are verified locally only.

**Known limitations**

- A long dash beside a number or currency sign stays, so copies differing only there are not
  matched. On this corpus normalization found no candidate beyond identical canonical text.
- Fingerprints cover extracted text only, not comments, notes, text boxes or images.
- Readiness recomputes the result on every `--all` run. The new real report has not been through
  `--all --dry-run`; acceptance and refusal are covered by tests on synthetic data.
- The `CLAUDE.md` section 9 starter-state text still says normalization does not exist.

**Remaining blockers for full-corpus ingestion:** lifecycle facts for the whole corpus; the
`--all --execute` wiring; a budget above the $1.00 cap. Separately open: calculator routing for
deadline questions without a case number, and release-aware retrieval.

### Corpus lifecycle eligibility — rule set A (completed; commit `9e10552` on `feat/corpus-lifecycle`, `--no-ff` merge `5683fa7`; pushed, CI run 49103145273 success)

Baseline lifecycle facts for every version. Approved by the user with safeguards; the eligibility
engine's date logic is unchanged. Decisions D180–D185 replace the pilot's D151–D154.

1. **`app/lifecycle/evidence.py`** (statements in documents), **`baseline.py`** (rules),
   **`coverage.py`** and **`scripts/lifecycle_report.py`** (report).
2. **Uncertainty:** `Evidence.PROVISIONAL`, `EligibilityDecision.provisional`, carried into the
   answer context and spans; an answer quoting a provisional version says so.
3. **Consumers:** the answer path derives once per process; release states add events on top of
   the corpus facts (closes item 88's "only touched families").

**Coverage at reference `799585d`** (338 versions, 364 files, all accounted):

| Category | Versions | Files |
|:--|--:|--:|
| Confirmed | 98 | 98 |
| Provisional | 211 | 213 |
| Unresolved | 27 | 27 |
| Blocked | 2 | 26 (collision copies, 20 e-mails, 2 other unidentified) |

Ends: 200 open, 109 superseded (53 inferred, 35 by `Replaces`, 21 by `Supersedes`), 2 expired,
27 unknown. Eligible on 2019-01-01: 106; 2022-01-01: 143; 2026-11-24: 200.

**Unresolved (27):** 7 no effective date; 9 status stated nowhere; 5 followed by a later version
that nothing says replaced them; 4 depend on a missing successor date; `DOP-210@v1` and
`DOP-211@v1` dated only by the blocked collision copies.

**Rules corrected after reading real results, each with a test:** a file title ("Customer
Withdrawal of a Claim") is not a page marker; an `ARCHIVE — DO NOT USE` stamp stops that copy
being open but not a stated ending; an untrusted row blocks only the version it names; a
collision copy is not an "unidentified file"; a blank registry version on an identified file is
not a missing version.

**Changed test expectations** (approved rules replace D151–D154):

| Test | Change |
|:--|:--|
| Pilot unit tests | single-source start and status are usable and provisional; two more `Supersedes` wordings are read; no statement leaves the predecessor unknown and the latest open |
| Release leakage regression | `POL-900`, untouched by releases, is now visible from its start; a new case proves it is not visible earlier |
| Real release replay | exact eligible sets now compared for the families the events name; a new check requires every other family to equal the baseline at every checkpoint |
| Retrieval context guard | one field added: `provisional` (yes/no) |

**Verification (2026-12-13, Windows, uncommitted tree, one step at a time):** format, lint and
strict types pass; `pytest -m "not live and not ocr"` as 15 non-overlapping batches over all 139
files: **2,888 passed, 11 skipped, 0 failed** of 2,899 selected (23 deselected);
`scripts.lifecycle_report` exits 0 with every version and file accounted; catalog file and Task 19
manifest hashes unchanged; reference clone clean. Not run: Linux CI, live and `ocr` tests, any paid
call; no evaluation question was read by the rules or their tests.

**Closure review (user-requested):** all 15 versionless registry rows that name a document are
counted in their version's evidence and none disagrees with another source; a contradicting one
now has tests (it makes the status conflicting or the start unknown). **Defect found and fixed:**
an ending aimed at a list ("retire JA-1 and JA-2") blocked only one of them; coverage on the real
corpus is unchanged by the fix. Provisional status is tested through the whole question-to-answer
path. After the fix: format, lint and strict types pass; all unit and regression tests **2,785
passed, 2 skipped**; the lifecycle, passage-cap and release-replay corpus tests **37 passed**.

**Limits:** rules read wording, so an unusually phrased withdrawal can be missed; a wrong registry
date or status is trusted as provisional; statements inside release documents do not end other
baseline documents; document-version validity only (rule-level dates are still item 43).
Nothing is persisted, and no index or full-corpus retrieval exists yet.

**After merge:** on `main` (tree identical to the branch), format, lint and strict types pass and all
unit and regression tests pass (2,785 passed, 2 skipped; an earlier run was stopped by the user
and repeated). The corpus integration tests were not repeated. CI run
[49103145273](https://github.com/Manoj10041996/policypilot-project/actions/runs/49103145273) on
`5683fa7` (Ubuntu): **success**, first attempt, 2,795 passed, 115 skipped, 23 deselected; format,
lint, types pass. pages-build-deployment run 49103143673 success. CI has no reference corpus, so
the coverage figures and corpus tests are verified locally only.

**Remaining blockers for full-corpus answering:** the `--all --execute` wiring; a budget above the
$1.00 cap; retrieval and `scripts.ask` using these facts beyond the `CPS-SOP-211` sample; reading a
release state and indexing release content. Separately open: calculator routing for deadline
questions without a case number; rule-level effective dates (item 43).

### Full-corpus indexing wiring (completed offline; commit `03b01db` on `feat/full-corpus-indexing`, `--no-ff` merge `332e8bd`; pushed, CI run 49113462882 success)

`--all --execute` now indexes an approved plan into its own workspace. No paid call, live store or
ingestion has been made. Decisions D186–D189.

**Two different counts over the same 338 versions.** `--all` selects by **identity** (is it known
which document and version a file is?). Lifecycle coverage describes **validity dates** (is it
known when the version applies?). They do not add up to each other:

| Indexing class | Confirmed | Provisional | Unresolved | Blocked | Total |
|:--|--:|--:|--:|--:|--:|
| identity confirmed | 98 | 105 | 15 | 0 | 218 |
| identity provisional | 0 | 101 | 10 | 0 | 111 |
| no quotable text (scans) | 0 | 5 | 2 | 0 | 7 |
| identity collision | 0 | 0 | 0 | 2 | 2 |
| **Total** | **98** | **211** | **27** | **2** | **338** |

(Columns are lifecycle categories.) Indexing does not consult lifecycle: the 25 unresolved
versions among the 329 would be indexed but never used as evidence, because retrieval filters on
eligibility. Lifecycle rules are unchanged.

**What changed:** strict budget mode (reservation on disk before each request, byte-bound input,
retries charged); resume of budget-stopped and cancelled versions, and adoption of a version
finished but not yet recorded; separate ledger, records and switch per workspace; plan hash also
binds the options, budget, index, database and LightRAG version.

**Verification (2026-12-13, Windows, uncommitted tree):** format, lint and strict types pass;
`pytest -m "not live and not ocr"` as 15 sequential batches: **2,945 passed, 11 skipped, 0 failed**
of 2,956 selected (23 deselected); offline dry runs for the full selection and a 25-version pilot;
sample workspace, ledger and manifests hash-identical; no corpus workspace created. Not run: Linux
CI, live and `ocr` tests, any paid call.

**Limits:** verified with a real LightRAG over file stores and a fake model only; Pinecone and
Neo4j resume behaviour, real extraction output, rate limits, memory use at 2,900 chunks and
Pinecone charges are untested. A hard kill can lose cached extractions not yet flushed, which are
then paid again (item 47).
The "workspace already holds data" refusal checks the local LightRAG folder only, not Pinecone or
Neo4j. A ledger line torn by a crash makes the next run stop rather than guess the total.

**After merge:** on `main` (tree identical to the branch), format, lint and strict types pass and
175 budget, resume, execution and ingest tests pass; the full suite was not repeated. The sample
index and ledger are unchanged (the sample ledger totals the same under the new code). CI run
[49113462882](https://github.com/Manoj10041996/policypilot-project/actions/runs/49113462882) on
`332e8bd` (Ubuntu): **success**, first attempt, 2,841 passed, 115 skipped, 23 deselected; format,
lint, types pass. CI verifies the wiring with fake models and stores only.

**Next, each needing approval:** set the run budget (currently 1.00), re-run the dry run and
approve a paid 25-version pilot (about $2 at the sample's rate; its selection is 20 committee
minutes and 5 procedures); then the full run (about $25 plus unmeasured entity summaries; worst
case $146, stopped by the cap); then retrieval reading the new workspace.

### Backend completion (branch `feat/backend-completion`, pushed, not merged; 2026-12-13)

Approved completion scope. Built offline; then one approved paid pilot (below).

| Change | What | Verified by |
|:--|:--|:--|
| `POST /ask` | CLI path over HTTP, one error shape, paid calls a server setting | tests; container smoke test |
| Deadline questions with their own facts | parsed by code, periods from verified regulation text; ambiguity falls through | tests; 6 development questions answered, dates checked by hand, **not** compared with reference answers |
| Routing fixes | "by what date" is deadline wording; a count stated by a report is not a database aggregate | tests |
| Index selection | `POLICYPILOT_DOCUMENT_INDEX` picks the full-corpus workspace | tests with fake stores |
| Release states | `POLICYPILOT_RELEASE` picks catalog, facts and checkpoint; evaluation follows its checkpoint | tests; real releases applied offline to a scratch folder |
| Release indexing | `scripts.ingest --all --release N`: index additions, remove deletions, plan-hash bound | tests with fake model and stores; **never run live** |
| Operations | `/health/ready`; strict, restart-persistent server budget | tests; container smoke test |
| Deployment | `Dockerfile`, `backend` Compose service | image built; ready 200, calculation answered, model question refused 503, non-root, read-only |
| Submission | `scripts.verify_submission`, `ARCHITECTURE.md`, `changes_applied.md` | tests; validator reports the two files still missing |

Real release increments against the 329 baseline versions: 28, 11 and 6 chunks to add, none to
remove. Development run `dev`, deadline and database types: 11 ran, 0 judged (free text).

Also: deadline yes/no answers are given only as far as the dates prove them (a business-day step
done within as many calendar days is on time under any calendar); `app/retrieval/conflicts.py` is
connected through `app/generation/precedence.py` (applicability, scope, recorded supersession; no
document-type ranking; in-text override wording is not read); every model request has a total
deadline and retries back off.

**CI (Linux):** `f7c8945`, run 49132319444: success, 2,963 passed, 115 skipped, 23 deselected. The
skipped tests need the reference corpus and are verified only by a local run. An earlier run
(`669dd92`) failed: the new submission validator was missing from the list of evaluation entry
points.

**Paid pilot, `corpusv1` (approved, $3 cap):** 24 of 25 versions indexed (222 chunks); the 25th
(`CPS-SOP-205@v1`) stopped at the cap during entity summaries. Ledger **$2.98386433**, of which
$0.132075 is held for six requests with no response. 471 chat calls (652,265 input, 428,526 output
tokens, $2.794895; latency median 8.3 s, p95 25.4 s), 768 embedding calls ($0.056828). Wall time
31 minutes. A first attempt stalled because the laptop entered Modern Standby (Kernel-Power 506 at
the last request, 507 eight minutes later); the run was resumed with the system kept awake.
**Consistency:** manifest = processed status; 222/222 chunks verbatim in canonical text and present
in Pinecone with the right version; Pinecone entities = Neo4j nodes (1,960); one relationship
vector (3,436) has no graph edge (3,435) and 14 chunk records of the unfinished version remain.
Sample files, catalog and sample namespaces unchanged. **Retrieval** (production path, stored
vector as query, no model call): the unfinished version was never returned, a date before the
documents returned nothing; 6 to 13 s per question, because the index is opened for each one.

**Hybrid full-corpus index (approved, no paid calls):** workspace `corpuslocal`, Pinecone index
`policypilot-stella`. **329 of 329 versions, 2,927 chunks**; local model extraction on 30 versions
(158 chunks), the rest search only, because the run was stopped for lack of memory. Manifest,
LightRAG status, canonical text and Pinecone records agree for every chunk (each namespace also
holds the adapter's reserved barrier record). Sample files and catalog byte-identical; pilot
namespace counts unchanged. All corpus-dependent tests pass locally (114).

**Fixed while finishing it** (each with a failing test first): the embedding model loaded inside
LightRAG's timed call; a deletion killed midway could not be resumed; a failing local selector
raised instead of abstaining; the selector comparison timed retrieval for one model only; the
first document question loaded the corpus facts and model inside the 60 s step timeout.

**Measurements (approved $0.50, spent $0.149):** see `submission/EVAL_REPORT.md`. Stella kept;
graph evidence marginal; local selector chosen after review of the two answers that differed.

**Since then (2026-12-13/14):** the local selector was chosen and the configuration frozen;
releases 1 to 3 were applied and indexed (334 versions, 2,959 chunks); `baseline`, `release_1`,
`release_2` and `release_3` ran on all 117 questions with no paid call; `predictions.jsonl` comes
from `release_3`; five failures are analysed. Results and every run: `submission/EVAL_REPORT.md`.

**Not done:** any human review of answer correctness; aggregate case counts; the demo video.
**Limits:** no authentication; a torn ledger line stops paid requests; the LLM cache of a deleted
version may survive a crash between its deletion and the cache purge; a single failed request
stops an indexing run when `--max-retries 0`.

## 4. Decisions

| # | Decision | Reason |
|:--|:--|:--|
| D1 | `C:\policypilot-project` is the implementation repo; `p1-policypilot/` is a separate, ignored, read-only reference clone | User decision; keeps supplied data out of our history and unchanged |
| D2 | Python 3.13.12 with the user-created uv project and `.venv`; no `uv init`/`uv venv`. The original Task 02 "Python 3.12" requirement is outdated | User decision (Tasks 01 and 02) |
| D3 | `CLAUDE.md` is standalone: no imports, no `.claude/` dependency | Task 01 requirement |
| D4 | `.claude/` settings, rules and hooks deferred; not created by Claude | User decision |
| D5 | Application code reads supplied data through a configurable reference root (`POLICYPILOT_REFERENCE_ROOT`) | Reference clone lives outside the tracked tree |
| D6 | Reference clone keeps repository-local `core.autocrlf=false`; corrected in place rather than re-cloned | Byte-exact source text is required for SHA-256 checks and verbatim quotes |
| D7 | uv 0.11.4 for all commands, enforced with `required-version = ">=0.11.4"`; neither uv installation nor PATH modified | User decision |
| D8 | `uv_build` backend with `module-root = ""` (root-level `app/`, no `src/` layout); editable install | User decision; matches the `CLAUDE.md` layout |
| D9 | Package version has one source: `pyproject.toml`, read at import time via `importlib.metadata` | Prevents version drift |
| D10 | pytest `--import-mode=importlib`, no `__init__.py` in `tests/` | Keeps the project root off `sys.path`, so tests prove the installed package imports |
| D11 | Simplified Git workflow (replaces GitHub Flow): `main` is stable and verified; significant tasks run on a local feature branch, merged locally with `git merge --no-ff` after approval and post-merge verification, then `main` is pushed. Pull requests optional; feature branches pushed only on request; small documentation-only changes may go directly to `main` with approval; no force-push | User decision (individual learning project) |
| D12 | Stack and architecture unchanged from `CLAUDE.md` and the diagram | No change requested |
| D13 | Network Git commands run non-interactively (`GIT_TERMINAL_PROMPT=0`, `GCM_INTERACTIVE=never`, timeout); prefer `git fetch` + `git merge --ff-only` over `git pull` | A PowerShell `git pull` hung on a hidden credential prompt after the PR #1 merge |
| D14 | `scripts.check` runs tools as `python -m <tool>` with the current interpreter, not nested `uv run` | Same locked environment; avoids the older uv on the Git Bash PATH |
| D15 | mypy checks `app` and `scripts` in strict mode | `scripts/check.py` is real code; tests are linted by Ruff and exercised by pytest |
| D16 | Ruff line length 100; rules E, W, F, I, B, UP, SIM | User decision; common modern limit with import sorting and bug-prone-pattern checks |
| D17 | Offline network guard for tests not marked `live` (patches `socket.create_connection`, `getaddrinfo`, `socket.connect`, `connect_ex`) | User decision; makes "offline by default" enforced instead of assumed. Limits documented in `tests/conftest.py` |
| D18 | `.gitattributes` forces LF for text and keeps the diagram byte-exact (`-text`) | Consistent line endings despite the system `core.autocrlf=true` |
| D19 | CI: one Linux job on `ubuntu-24.04`; triggers `push`, `pull_request`, `workflow_dispatch`; workflow runs only `uv python install`, `uv lock --check`, `uv sync --locked`, `uv run --locked python -m scripts.check` | User decision; CI and local checks are identical and quality logic is not duplicated |
| D20 | Least privilege: `permissions: contents: read`, `persist-credentials: false`, no secrets | Public repository; CI needs no write access or credentials |
| D21 | Actions pinned to verified full commit SHAs with version comments; uv pinned to 0.11.4 (enforced equal to `required-version`); cache keyed on `uv.lock` | Reproducibility and supply-chain safety |
| D22 | Concurrency group `${{ github.workflow }}-${{ github.ref == 'refs/heads/main' && github.sha || github.ref }}` with `cancel-in-progress: true`: one group per branch or pull request, one group per commit on `main` | GitHub docs: a group holds one running and one pending run; `cancel-in-progress` cancels only the running one, and a newer run always replaces a pending one (default `queue: single`). A shared `main` group could therefore drop a pending `main` commit; a per-commit group guarantees each `main` commit a completed run. Scoping by workflow name never cancels other workflows. (`queue: max` cannot be combined with `cancel-in-progress: true`.) |
| D23 | Feature branch `chore/ci-workflow` pushed to observe CI before merging (one-off exception to D11) | User decision; never merge an unverified workflow |
| D24 | Settings use the exact `.env.example` names; precedence: init arguments > environment > `.env` > defaults; empty means unset; unknown `POLICYPILOT_*` names rejected (environment and dotenv); errors name variables, never values; credentials `SecretStr`; budget optional at startup but required by `require_run_budget()` | User decisions; fail fast on typos without leaking secrets |
| D25 | Date contract: explicit `as_of` > case notice date (case questions) > supplied `today`; missing notice date gives `UnresolvedAsOf`, answered as a `missing_evidence` refusal with null `as_of`; strict `YYYY-MM-DD`; future dates allowed; business time zone deferred | CLAUDE.md section 5; never invent a date |
| D26 | Test client dependency is `httpx2` 2.18.0 (dev only), not `httpx`: Starlette 1.10's `TestClient` imports `httpx2` first and treats `httpx` as deprecated (`StarletteDeprecationWarning`; its tested range is `httpx<0.29`) | User-approved; verified with the locked FastAPI 0.165.1 / Starlette 1.10.0 |
| D27 | Built-in logging with a JSON formatter and an allowlist (`request_id`, `method`, `route`, `status_code`, `duration_ms`); exceptions by type only; one handler on the non-propagating `app` logger; server-generated request IDs; Uvicorn access log disabled in `app/main.py` (it prints raw query strings) | User decisions; no bodies, questions, query strings, headers, cookies or secrets in logs |
| D28 | FastAPI telemetry off (`tracing`, `metrics`, `logs`, `operation_spans`, `auto_configure` all false) | No exporter is wanted yet; prevents environment-driven export of exception messages |
| D29 | Prediction serializer, evaluation schema and lifecycle/status models deferred | `.claude/rules/evaluation.md` and `.claude/rules/ingestion.md` are missing |
| D30 | API integration tests (`tests/integration/test_api_health.py`) are skipped on Windows only (`skipif(sys.platform == "win32")`, reason in the module); not `live`; the offline guard is unchanged | User decision (option B); they run on Linux locally (Docker) and in CI |
| D31 | Task 05 feature branch pushed for CI verification before merging (task-specific exception to D11) | User decision; API tests must pass on Linux CI before merge |
| D32 | Inventory readability = stdlib **structural** validation (status `structurally_valid`), explicitly not document parsing; no parser or OCR dependencies yet | User decision (Task 06); parsing is the next phase |
| D33 | Systems are the top-level corpus folders; formats come from the lower-case extension and must pass the format's structural check (a mismatch is `invalid_structure`); registry rows are joined by exact relative POSIX path, values kept raw | Folder layout is the stable source signal; reconciliation of registry values is a later task |
| D34 | Fatal for the inventory (`ok` false, CLI exit 1): any non-valid file, unregistered file, registry path with no file, or file outside a system folder. Reported but not fatal: duplicate registry paths and identical-content groups | User decision; known supplied duplicates must not block ingestion |
| D35 | Corpus counts live only in the integration test, which skips (with a reason) when the reference clone is absent, as in CI | User decision; no hard-coded counts in business logic |
| D36 | Links and junctions are refused (`refused_link`), never followed; non-regular files are `not_regular_file`; OOXML packages declaring more than 256 MiB uncompressed are rejected before decompression | Restrict file access to the source root; untrusted documents |
| D37 | One parsed-document contract for every format: exact `canonical_text`, ordered blocks with code-point offsets validated against it (slice equality, in order, no overlap), deterministic `SourceLocator` without path or doc ID; `page`, `sheet`, `cell_range`, `slide` reserved for later parsers | Verbatim citations need exact offsets; future parsers reuse it |
| D38 | HTML text follows browser rendering (ASCII whitespace collapsed, `<br>` = newline, entities decoded, NBSP and typography kept); constructed canonical text joins blocks with one newline; head/script/style/template/noscript/comments excluded; links never followed | User-approved; no further normalisation (retrieval text is a later step) |
| D39 | Each text node joins exactly one block (block elements flush the buffer); paragraphs inside a list item stay list items; list numbers stored in `list_ordinal`, never inserted into text | No duplicate evidence; corpus has 761 `<p>` inside `<li>` |
| D40 | Table rows are blocks (`cells` with their column `header`, `" \| "` joined text); header rows from `<thead>` or all-`th` rows; `colspan` expanded; `rowspan` and nested tables reported as warnings | Preserve header-to-cell relationships without guessing |
| D41 | Email canonical text = exact decoded `text/plain` body (strict charset decode, line endings kept); thread split at a `---` line followed by `From:`; in-body and envelope headers kept as written; dates never parsed or reconciled | Messages and headers preserved; reconciliation is a later task |
| D42 | Every parse failure raises `DocumentParseError(format, reason)`; formats without a parser raise its subclass `ParserNotAvailableError` | Explicit failure reporting |
| D43 | XLSX: one heading per worksheet (workbook order), one table-row block per non-empty row with `sheet`, `cell_range` (`A3:D3`) and per-cell `ref`; `row_index` = Excel row − 1; cells from the sheet's first used column to the row's last non-empty (or formula) cell | Worksheet/cell locators for citations |
| D44 | XLSX header row = first non-empty row only when all its non-empty cells are bold in the file; data cells take their column's header; About sheets (no bold) keep key/value rows without headers and are not interpreted | User-approved for this corpus; no guessing from content; metadata extraction is a later task |
| D45 | XLSX values: text exactly (whitespace-only = empty), integers and integral floats without `.0`, other floats shortest round-trip, `TRUE`/`FALSE`, ISO dates; display formats not applied (reported) | Exact values, no hidden normalisation |
| D46 | Formulas are never executed: cached results are used with a "may be stale" warning; a missing cached result leaves the cell empty with a warning | User decision |
| D47 | PPTX: slides in presentation order, `slide` from 1; title placeholder = heading and section path; other paragraphs in shape order (groups included; `\v` line breaks → `\n`; surrounding whitespace trimmed); tables with the table's own first-row header flag; notes body paragraphs as `speaker_notes` after the slide content | Slide locators and notes preserved separately |
| D48 | OOXML core properties are read from the package XML as written into `headers` (`dc:`, `dcterms:`, `cp:` names); empty ones omitted; `title` only from `dc:title`; never used as effective dates. The libraries' own property objects are not used because they fill defaults | User decision; no invented metadata |
| D49 | OOXML parsers run the inventory structural check first; library load errors become `could not be opened (<ExceptionType>)`; partial extraction (merged cells, hidden content, comments, charts, drawings, pictures, error values, number formats, library notices) is reported in `warnings` | Explicit failure and partial-extraction reporting |
| D50 | Task order: finish all document parsers (Task 09, PDF and DOCX) before normalization and fingerprinting (Task 11); the Task 11 plan was presented and deferred. Task numbers are kept as assigned (Task 10 not yet specified) | User decision (Approach B), 2026-12-08 |
| D51 | PDF library: pdfplumber 0.11.11 (MIT) for text PDFs instead of PyMuPDF, because it exposes marked content (MCID and tag per character) so the PDFs' own tags give headings, lists, tables and page furniture; the structure tree is walked by the parser to resolve each reference's page | User decision (Task 09A) |
| D52 | PDF text = characters of each element's marked content concatenated in tree order, exactly as encoded; no inserted spaces; block whitespace trimmed; H1–H6 headings, P paragraphs, L/LI items (label excluded, numeric label = `list_ordinal`), Table/TR/TD rows (cell paragraphs joined by `\n`); `page`/`page_end` from the pages whose text the block uses | Exact quotes; corpus evidence (item 4) |
| D53 | Table header row (PDF and DOCX) = first row when all its non-empty cells are bold (or all TH, or a DOCX repeat-header row), as XLSX D44 | 228/228 PDF and 895/895 DOCX first rows bold |
| D54 | Running headers/footers (PDF `/Artifact`, DOCX header/footer parts) stay out of body text and are kept as written in `headers` (`page_header`, `page_footer`, DOCX `first_page_*`/`even_page_*`) with `pages` (PDF) or `part` (DOCX); PDF `/Info` kept as `pdf:` fields, title from `pdf:Title`, never used as dates | User decision; provenance for metadata and quotations |
| D55 | DOCX list numbers follow Word: a counter per abstract numbering definition and level, deeper levels reset, `startOverride` restarts; numbering continues across separate lists | Matches the printed numbers in the corpus PDFs (lists continue 1–2, 3–6, …) |
| D56 | PDF without text on any page = `DocumentParseError` "... OCR required"; image-only pages inside a text PDF, text outside the structure tree, and untagged PDFs (fallback: paragraphs per page by line spacing) are reported in `warnings`. DOCX content that is not extracted (tracked changes, content controls, text boxes, notes, comments, images, merged or nested table cells) is reported in `warnings` | Explicit failure and partial-extraction reporting; OCR is Task 09B |
| D57 | OCR (Task 09B) accepted as restricted capability, not accuracy-passed. `recognized_only` OCR text may help locate candidate evidence only; it cannot independently support factual answers, exact citations, authoritative metadata or trusted knowledge-graph relationships. Only `source_verified` OCR spans (matching a user-reviewed reference of the same page image) are eligible evidence. Eligibility travels with every block and derived chunk; a mixed chunk takes the weakest. References, page images and transcripts stay outside Git | User decision, 2026-12-08; held-out accuracy targets failed (`docs/TASK_09B_OCR.md` §9–§11) |

| D58 | Metadata candidates (Task 10) are read only from the front matter (first 20 blocks), back matter (last 10 blocks; a table counts by its first row) and running headers/footers, with a fixed label list; body text is not searched. Each candidate keeps raw value, comparison form, source location and citation eligibility. Text furniture is matched in its exact format; OCR furniture with the tolerant Task 09B reader, values never corrected | Glossaries, findings and related-document tables reuse the label words; deterministic and explainable |
| D59 | Reconciliation outcomes per registry row and field: `agree`, `conflict`, `document_conflict`, `document_only`, `registry_only`, `neither`, `unverified_ocr`, `not_comparable`. A selection is provisional, in comparison form, with its basis (`agreement`, `document_only`, `registry_only`); conflicts, internal conflicts, incomparable values and paths with several registry rows select nothing; unverified OCR is never selected and never confirms the registry. No value becomes authoritative in Task 10 | User decisions 2 and refinements 2–5, 2026-12-08 |
| D60 | Meaning is not assumed: a generic printed "Status" is compared with the registry lifecycle status; only an explicit "Status at Issue" is kept apart (`not_comparable`). "Issue/Issued Date" is never an effective date; a label naming both ("Effective / Issued Date") gives both fields the same value because the document states it | User decision 1(a) as refined, refinement 7 |
| D61 | Archive/history folders, printed archive markings and file-name versions are discrepancy signals (flags), never lifecycle evidence; they fill or change no field. Every registry row is reported once with `compared`, `file_missing`, `not_structurally_valid`, `parse_failed` or `ocr_transcript_unavailable`; unavailable documents claim no field outcome | Refinements 6 and 10 |
| D62 | Version catalog: one SQLite file at `POLICYPILOT_CATALOG_PATH` (default `artifacts/catalog/catalog.sqlite`, Git-ignored), standard `sqlite3`, `STRICT` tables, foreign keys on, `PRAGMA user_version` = 1. Nine tables: `ingestion_events`, `source_texts`, `source_files`, `registry_rows`, `document_versions`, `version_fields`, `path_mappings`, `identity_issues`, `lineage_links` | Approved plan; architecture "Metadata Catalog (SQLite)" and "Versioned Source Text" |
| D63 | Identity key `{doc_id}@v{version}`, only from Task 10 selections (never file-name versions, never unverified OCR). Files without complete evidence stay `unresolved` with their candidates and canonical text. Emails: `EML-NNN` from the file name is a doc-ID candidate (basis `email_filename_convention`) only for `email/YYYY-MM/EML-NNN <subject>.eml` and only when registry and document give no ID; no version is assigned | User refinements 2, 4, 8 |
| D64 | Same key and same bytes at several paths = one version with several locations. Same key with different bytes = collision: the version is `blocked_identity_collision`, the baseline selects no canonical text, every claimant file, text and Task 10 record is kept with an issue per claimant. Existing versions are never overwritten: later conflicting content moves the version into collision but keeps its text and metadata | Refinement 5 |
| D65 | Path mappings are separate from validity: closing a mapping (`replaced_at_path`, `removed_from_path`) never changes a version's status, validity or lineage. Validity is half-open `[valid_from, valid_to)`; `valid_from` = combined effective date; `valid_to` is never inferred (empty); status is never defaulted | Refinement 6; ingestion rules §5 |
| D66 | Retrieval eligibility has only `undetermined` and `blocked_identity_collision` (database CHECK); unknown validity cannot make a version eligible. Lifecycle rules and Task 11 normalization/fingerprinting must exist before retrieval indexing | Refinements 7, 12 |
| D67 | A version's metadata combines all its registry rows: any `conflict`/`document_conflict`, or different selections → `disputed`; one value → `confirmed` if any row agreed, else `provisional`; none → `unknown`. Evidence per row keeps the Task 10 outcome, basis, comparison form and the raw registry value. Selected values are Task 10 comparison forms (titles, owners, statuses case-folded); `source_system` is the raw registry value | Refinement 4 |
| D68 | Provisional classification from a fixed doc-ID prefix table: document type plus authority tier (POL policy; CPS-SOP, DOP procedure; JA job aid; WI, PAGE, FAQ, EML wiki/FAQ/email; all others `unclassified`; no prefix maps to "standard"). A label only, never used to resolve conflicts | Refinement 1; architecture authority order |
| D69 | `emitted_at` is kept as supplied and is empty when unknown (the baseline states none); `recorded_at` is the catalog's own UTC time; baseline `published_at` is empty | Refinement 3 |
| D70 | Safety: history is append-only (triggers refuse deletes and identity/text rewrites; only closing an open mapping and moving a version into collision are allowed). A build writes a temporary copy, checks SQLite integrity, foreign keys and every text hash, then atomically replaces the catalog. Same baseline (input and plan digests) → `unchanged`, nothing written; different baseline → refused (exit 3); any failure leaves the previous catalog byte-identical. Canonical text is stored once per (source SHA-256, parser, parser version) with its weakest citation eligibility; OCR provenance stays in the stored parsed document | Refinements 9, 10 |
| D71 | `as_of` (when rules must apply) and the checkpoint (how much history is known: `Checkpoint(0)` = baseline, `Checkpoint(N)` = after release N, named like the evaluation checkpoints) are independent inputs. Every lifecycle fact records `known_at`; facts learned after the checkpoint are invisible. Learning a fact early never makes it apply early; learning it late does not stop it applying to earlier dates | Task 14 refinement 1; CLAUDE.md §5 |
| D72 | Version validity is half-open `[valid_from, ends_on)`: in force on the start date, not in force on the end date. Expiry: `ends_on` is the first day no longer in force; an expiry stated as a last day in force X is converted with `first_day_not_in_force(X)` = X + 1 | Refinement 7; ingestion rules §5 |
| D73 | A start is known or unknown (missing, unverified, conflicting). An end is a known end, an established open end (needs an explicit `OpenEnd` fact) or unknown. Unknown is never treated as open, and an unknown start or end is never eligible. Status labels (`superseded`, `expired`) are not boundaries; unverified date facts stay unresolved | Refinements 2, 6; D66 |
| D74 | A version is not eligible before its start, even when already known at the checkpoint (future-effective); its predecessor stays in force until the successor's start | Data guide; CLAUDE.md §4 |
| D75 | Supersession needs an established `ValidityEnd` (cause `superseded`) naming the successor; it must end on the successor's known start (otherwise unresolved) and the successor must be known at the checkpoint. It is never inferred from version numbers or effective dates; deriving baseline lifecycle facts is a separate pending task | Refinement 3 |
| D76 | End facts with different causes combine to the earliest date and report every cause on that date; one cause with two dates is a conflict (unresolved). An explicit correction (`corrects`: same fact kind, version and end cause, not learned before its target) replaces the corrected fact from its checkpoint on; an invalid correction is an input error | Refinement 6 |
| D77 | Retirement closes validity at its effective date: eligible before, `retired` on and after; the version stays in lineage history | Data guide `RETIRE`; architecture |
| D78 | `VersionDeleted` removes the whole version from operative and history results for every date at its checkpoint and later. `SourceRemoved` (a path-specific DELETE) removes only that source location; the version and its other sources remain; removing the last source gives `no_available_source`, not a deletion | Refinement 4 |
| D79 | Identity is checkpoint-specific: the assessment of the latest checkpoint that made one applies; disagreeing assessments within one checkpoint are unresolved; a collision stays blocked until an explicit reassessment, and removing a conflicting source does not reassess | Refinement 5; D64 |
| D80 | Two versions of one document eligible on the same date are both blocked (`overlapping_versions`), never chosen by recency. Document-version validity is separate from rule validity (rule table later). Lifecycle eligibility never establishes citation eligibility (D57 unchanged). Task 14 is pure: no SQLite migration, release application, retrieval integration or external service | Refinements 8, 9, 11; CLAUDE.md §5 |
| D81 | Neo4j is Community 5.26.34 pinned by tag and digest `sha256:0bf0ec1c…cc88` (verified by pulling), built locally as `policypilot-neo4j:5.26.34` from `docker/neo4j/Dockerfile`; 5.26.35 (published 2026-12-08) was not chosen. APOC stays disabled (LightRAG has a fallback) | Task 15; LightRAG 1.5.8 source |
| D82 | No new credential settings: `NEO4J_AUTH` is built inside the container from the existing `NEO4J_USERNAME`/`NEO4J_PASSWORD`; an empty password stops the container; compose files avoid `${VAR:?}` so other services (OCR) work without it | Task 15 approval conditions |
| D83 | Connection waits are bounded: timeouts = request timeout capped at 10 s, retries only for `ServiceUnavailable` up to `POLICYPILOT_MAX_RETRIES`, authentication errors never retried | Task 15; CLAUDE.md §7 |
| D84 | LightRAG is pinned to the stable `lightrag-hku==1.5.8` with no extras; the Pinecone adapter is registered only through `register_pinecone_adapter()`, which edits `STORAGES`, `STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]` and `STORAGE_ENV_REQUIREMENTS` in place, never reassigns them, refuses conflicts and rolls back on failure | Task 16; CLAUDE.md §2 |
| D85 | The adapter is a contract skeleton: data operations raise `PineconeAdapterNotImplementedError`, no in-memory fake, `initialize`/`finalize` no-ops; it must not be enabled for production indexing or retrieval until the real adapter replaces it | Task 16 approval conditions |
| D86 | The credential stays `PINECONE_API_KEY` in `Settings`; it is exported to `os.environ` only for LightRAG's check, and the adapter rejects empty or blank values because LightRAG tests only that the variable exists | Task 16; LightRAG 1.5.8 `check_storage_env_vars` |
| D87 | The adapter uses an EXISTING dense cosine serverless index (now exactly one, `policypilot`, D94) and never creates, recreates or deletes an index (the client interface has no such call); model identity is bound by two index tags (`policypilot_embedding_model`, `policypilot_embedding_dim`), because a dimension alone cannot tell models apart | Task 17 design refinement 1 |
| D88 | Pinecone namespace = `<workspace>.<chunks\|entities\|relationships>` (no `.` allowed in either part, so no collisions); workspace isolation separates corpora or snapshots and does not replace document-version eligibility, which stays with the lifecycle and retrieval layers; metadata and provenance declared by LightRAG are preserved; nothing is deleted on supersession | Task 17 design refinement 2 |
| D89 | Writes are buffered and flushed on `index_done_callback`/`finalize` under one lock; last operation per id wins; embeddings are cached on pending operations; a failed flush keeps every operation and raises `PineconeFlushError` (a `ReferencesIntactFlushError`); bounded timeouts and retries on transient errors only; no journal or extra store | Task 17 refinements 3 and 6; LightRAG 1.5.8 contract |
| D90 | Deletion consistency uses a reserved barrier record: its upsert LSN orders after all earlier writes in the namespace (the SDK's `delete()` returns `None` although the API returns the LSN header; reading it needs a private SDK path or raw REST, left as a pending decision); the flush waits (bounded) for `lsn_reconciled` to reach it, then proves deletion with an existence query for all matches; no LSN or no catch-up raises `PineconeConsistencyError`; a single absent fetch is never treated as proof | Task 17 refinement 5; Pinecone SDK 10.3.0 |
| D91 | Scores are cosine similarity returned as `distance`; `cosine_better_than_threshold` is inclusive, required and read from `vector_db_storage_cls_kwargs`; vectors and metadata are validated and never truncated or silently altered; zero vectors are rejected | Task 17 refinement 4 |
| D92 | `get_exact_count` raises `StorageCapabilityError` (Pinecone cannot be exact); read errors raise instead of reading as misses; `is_empty` is `True` only after a successful empty read; `drop` empties only its own namespace and reports failure as an error result | Task 17 refinement 5; LightRAG contract |
| D93 | `PINECONE_CLOUD` and `PINECONE_REGION` are validated settings for approved provisioning only; the adapter does not read them | Task 17 refinement 7 |
| D94 | One permanent index `policypilot` (dense, cosine, serverless AWS `us-east-1`, deletion protection, 1024 dimensions). The model `text-embedding-3-large` at 1024 was provisional and is now final (user's engineering selection after the evaluation; the index was created and verified, item 10); the dimension is irreversible, the model tag is not. Application data and smoke tests share the index and are separated by namespaces | User approval 2026-12-09 |
| D95 | Workspace names starting `smoke` (any case) are reserved for the live smoke test: `physical_namespace` refuses them unless `allow_reserved` is set, the adapter's class-level `allow_smoke_workspaces` is off by default, application code never sets it and a test scans `app/` | User requirement 5 |
| D96 | The live smoke test requires the shell gate `PINECONE_LIVE_SMOKE=task17`, uses only synthetic vectors, and addresses only the exact six namespaces of two generated `smoke<8 hex>` workspaces through guarded surfaces that raise before any request; cleanup always runs, deletes only those six, verifies and fails loudly; non-smoke namespace and count comparison is supplementary, not proof; no operation can create, delete or reconfigure the index | User requirements 2–4, 6–8 |
| D97 | The production adapter keeps the public-SDK barrier and has no private-SDK dependency (scanned); the private delete-LSN diagnostic is a separate file, unapproved for execution, behind a second gate | User requirements 9–10 |
| D98 | The embedding-model evaluation plan was a DRAFT in `docs/EMBEDDING_MODEL_EVALUATION_PLAN.md`; it was reconciled with `.claude/rules/evaluation.md` and executed on `feat/embedding-eval-infrastructure` (results and D99–D102 are recorded there; those numbers are reserved) | User requirement 11; CLAUDE.md section 8 |
| D99 | Candidate A (`text-embedding-3-large`, 1024 dimensions, requested directly, cosine) is selected as an explicit engineering decision after an inconclusive development comparison; no statistical superiority over small is claimed | User decision (2026-12-09); development run `fe1060e3ca75` |
| D100 | Large at 1024 is requested directly from the API because its derivation check failed (1 ranking mismatch, limit 0); thresholds and candidates were not changed; small stays derived, its direct fallback was approved and unused | User approval of plan revision 2 |
| D101 | `direct_models` and `direct_fallback_models` stay outside `config_hash` (identity, ledger and cache preserved) and are bound by `execution_config_hash` in the approval, the manifest and the frozen selection | User requirement; commit `772dd60` |
| D102 | Held-out confirmation was run once for candidate A: Recall@10 0.667 on 30 questions, criterion satisfied, cost $0.00008827; the held-out split is spent for tuning purposes | Approved confirmation stage |
| D103 | The smoke-test gate is `PINECONE_LIVE_SMOKE=task17`: the strict settings loader rejects any unknown `POLICYPILOT_*` variable, so the earlier `POLICYPILOT_` name made every live test error in setup; the old name opens nothing (tested) | User approval 2026-12-09 |
| D104 | Tests that assert absent credentials or an absent index name use `isolated_settings_env`: importing `lightrag` copies the working directory's `.env` into `os.environ` and `_env_file=None` does not stop the environment source | User approval 2026-12-09; tests only |
| D105 | After a filter deletion the surviving records are verified by exact ID and by their own synthetic vectors; a similarity query with the fixed probe vector cannot meet the 0.2 threshold and is not used for presence checks | User approval 2026-12-09; tests only |
| D106 | Live smoke verification is accepted: 7 passed, all six test namespaces cleaned up, index `policypilot` unchanged and empty; the private delete-LSN diagnostic remains deferred | User acceptance 2026-12-09 |
| D107 | `NEO4J_DATABASE` is always set explicitly (never left to LightRAG's own namespace-derived default) and verified by one read against the real server before LightRAG starts; a missing database is refused, never created and never retried against another database; `NEO4J_WORKSPACE` already set in the environment refuses startup (it silently overrides the constructor's workspace) | Task 18 safeguard 1; reproduced live without the guard (item 2) |
| D108 | PolicyPilot's own lineage/regulation graph uses distinct `PP*` Neo4j node labels, never LightRAG's entity labels, and every node and edge also carries an explicit `workspace` property that every read, delete and drop filters on — isolation by property, not by label alone | Task 18 safeguard 2; verified live with colliding key values across workspaces and against a real LightRAG entity |
| D109 | Lineage/regulation evidence (`GraphLink`) never carries a validity interval, status or eligibility flag; `verify_link` re-checks quote, offsets and canonical-text hash against the actual document before any link may be trusted | Task 18 safeguard 5; CLAUDE.md §4 |
| D110 | A lineage target named in the text but not resolvable in the catalog (an unparseable value, a self-reference, a missing/collided version or document, non-quotable OCR text) is reported `unresolved` with its reason and quote; it is never silently linked to a weaker target (for example the bare document when a named version is missing) | Task 18 safeguard 4; proven on the real `DOP-210@v3`→`DOP-210@v2` identity-collision case |
| D111 | Document-version identities must be inserted with `ainsert_custom_chunks` (or an equivalent per-document-scoped insert), never plain `ainsert`: plain `ainsert` deduplicates by content hash across the whole batch regardless of distinct explicit ids, so a second version with the same text as an already-processed one is silently never processed | Task 18 safeguard 3; confirmed against the pinned `lightrag-hku==1.5.8`; binds future ingestion work |
| D112 | Deleting a document-version must keep `delete_llm_cache=False` (the method's own default) unless it is first confirmed that no surviving version shares the exact chunk text of the version being deleted: LightRAG's extraction-cache key is derived from the chunk's content, not its id, so two versions with identical text share one cache entry, and `delete_llm_cache=True` can evict it even though a surviving version's own record still lists it | Task 18 safeguard 6; documented limitation, not a defect — the surviving version's stored entities, relationships, edges and vectors are unaffected either way; binds future ingestion work |
| D113 | Provenance for a LightRAG entity or relationship is read only from the dedicated chunk-tracking KV rows (`entity_chunks`/`relation_chunks`), never from the merged description text; a result says `truncated=True` when it had to fall back to the graph node's own, possibly `max_source_ids_per_entity`-limited, view | Task 18 safeguard 7; CLAUDE.md §5 |
| D114 | Deleting a document-version narrows a shared entity's or relationship's provenance to its surviving versions; it never removes an entity/relationship/edge/cache entry a surviving version still needs, and the deleted version's own `doc_status`/`full_docs` rows are removed | Task 18 safeguard 6; verified for a shared entity, a shared relationship and the deleted version's status row |
| D115 | `Neo4JStorage.drop()` removes a workspace's nodes/edges but not the indexes (one range, one full-text) it created for that label on `initialize()`; live-test cleanup looks these up by label via `SHOW INDEXES` (never by a guessed name) and drops them explicitly, then re-verifies none remain | Task 18 safeguard 8; found empirically (left behind by this task's own first test runs) |
| D116 | Live-test cleanup must not depend on a particular object (a specific `rag` instance) surviving long enough to clean up after itself: a test with two sequential LightRAG instances ("restart") originally cleaned up only inside the second instance's `finally`, so a failure before the second instance was ever built left data behind. Fixed to one outer `try`/`finally`, keyed only on the test's own randomly generated label, that always runs a label-scoped `DETACH DELETE` plus the index drop — proven by deliberately injecting a failure before the second instance was built, confirming 0 nodes and 0 indexes remained, then reverting the injection (byte-for-byte, diffed) | User review point 3 (2026-12-09); found while addressing it, not present in the originally reported results |
| D117 | The chat output-limit parameter is whatever the model actually accepts, found by a mandatory fresh availability probe at the start of every real run (`gpt-6.1-terra` requires `max_completion_tokens`, not `max_tokens`); the confirmed value is part of `config_fingerprint`; the probe is paid and is counted against the cumulative budget even when the run turns out to be a no-op | Task 19; observed: an idempotent re-run still costs about $0.00003 for the probe |
| D118 | A chat response is rejected when `finish_reason == "length"` even if it has text, when its content is `None`, and (extraction calls only, detected by the delimiter in the system prompt) when `<|COMPLETE|>` is missing; spend is settled and recorded before raising; an incomplete extraction can never produce `processed` or a manifest entry | Task 19 correction; proved through the real LightRAG insert path with fakes |
| D119 | Extraction uses `reasoning_effort="none"` (`low` did not reduce reasoning) with 3000 base completion tokens, one budget-gated 6000-token retry only on `length`, known-large chunks sent directly at 6000, no further escalation and `max_retries=0`; all of it is in `config_fingerprint` | Task 19 pilots 1–3 and the user-approved adaptive plan |
| D120 | Budget is one cumulative ledger across runs and restarts: reserve before each call, settle after; an unsettled record counts its estimated cost; cached input tokens are recorded but never discount the cost; a request of unknown outcome (timeout, kill) is recorded as an unsettled reservation, never omitted | Task 19; the ledger is `artifacts/task19/usage.jsonl` |
| D121 | LightRAG's cache identity must be set explicitly: `llm_model_name` is required by `build_sample_lightrag` and carries the real model plus the generation policy (`llm_cache_identity_name`: model, reasoning effort, output-token parameter, base and fallback limits), because the library's default (`gpt-4o-mini`) says nothing about the real call and its cache key excludes generation parameters; a changed policy therefore cannot reuse an entry produced under another, even in one workspace | Task 19; the three seeded entries were verified, then migrated by recomputing keys with LightRAG's own functions after the old keys were reproduced exactly |
| D122 | A changed generation configuration is applied in a fresh workspace, never by deleting cache: `adelete_by_doc_id` always keeps `delete_llm_cache=False` (D112), and a config-only change is refused unless `--allow-reindex` is given | Task 19; D112 stays in force |
| D123 | An interrupted custom-chunk document is resumed by repeating the same `ainsert_custom_chunks` call with the original chunks (LightRAG derives the operation id from the input), never by the generic enqueue pipeline | Task 19; found when a real run was killed mid-document |
| D124 | A failed run's workspace and its diagnostic artifacts are preserved as found and are never silently restored or wiped; reserved Pinecone `__pp_barrier__` records are excluded from semantic counts | Task 19; `task19sample` and its snapshot are kept |
| D125 | Provisional identities (a single source gave the version) are classified `indexable_provisional` and are **not** selected by `--all` unless `--include-provisional` is given; lifecycle eligibility is not consulted at index time (all 336 non-collision versions are `undetermined`, D66) and stays a retrieval-time filter. Default selection: 218 confirmed versions | Task 20 correction; ingestion rules §4 |
| D126 | A run continues past a failure only when the error is document-specific (`IndexingNeedsAttentionError`, `ReindexApprovalRequiredError`, `IncompleteChatResponseError`) and the document's row is read back as settled (not `processing`); a budget, storage (Pinecone, graph) or unknown error, an unreadable row or a row still `processing` stops the run and leaves the remaining versions `not_attempted`. Every version is journaled (`started` before any write; `processed`, `skipped`, `failed`, `aborted` after) with an fsync; a version whose last event is `failed` or `aborted` is not retried without `--retry-failed`. Exit codes: 1 failures, 2 budget stop, 3 storage or unknown stop | Task 20 decisions 3 and corrections |
| D127 | The plan hash binds the selected versions with their content hashes, the whole extraction configuration (chunking, models, dimension, output allowance, reasoning effort, adaptive fallback, known-large chunks, retries), the parser-preflight digest, the catalog baseline digests and the workspace. `output_token_param` is bound as `None` until the paid availability probe confirms it; the per-version `config_fingerprint` binds the confirmed value at execution | Task 20 correction |
| D128 | Full-corpus `--all --execute` is refused by the module constant `NORMALIZATION_READY = False` (Task 11); even when it is flipped, an exact `--approve-plan` hash is required and the execution wiring is not enabled (`NotImplementedError`) until its own approved increment | Task 20 decision 1 |
| D129 | Retrieval candidates point into canonical text: the chunk store's copy of a chunk is used only to locate it, and the candidate's text is a verbatim slice of the version's canonical text. A record that is malformed, of an unknown or malformed version, absent from the canonical text, or whose tracked chunk no longer exists is dropped and reported with a reason | CLAUDE.md §5: rebuild answer context from eligible canonical text; no silent skipping |
| D130 | Repeated text never receives a guessed position: if a chunk's text occurs more than once, `start`, `end` and `locator` are `None`, all occurrences (up to 20) are listed, and `quotable` is the weakest over every occurrence. The quote itself stays valid for citation because it is verbatim in the version | Review finding: the chunk store does not record which occurrence was indexed |
| D131 | As-of enforcement is a pure filter over injected eligibility decisions. Decisions must match the requested `as_of`, the checkpoint and the version key they are filed under, or the call is refused; a version with no decision is excluded (fail closed). `build_answer_context` is the only constructor of answer context and filters internally; its chunk type has no score, graph path or description field | User conditions 1 and 6; the lifecycle engine stays the single source of eligibility |
| D132 | `recognized_only` OCR text is locate-only: candidates over it carry `quotable=False` and are excluded as `not_quotable`; claim and override evidence must lie wholly in one quotable block | D57; CLAUDE.md §2 |
| D133 | Graph traversal is bounded by hops, neighbours per entity, entities visited and chunks returned, in a deterministic order, and the result says which bound cut it. Provenance comes only from chunk-tracking rows; the graph's own `source_id` is a counted, flagged fallback. Merged entity and relationship descriptions are never read | CLAUDE.md §5; user condition 6 |
| D134 | Adaptive over-fetching widens k, k×growth, … up to `max_fetch` and ends `enough`, `store_exhausted` (the store returned fewer records than asked) or `search_limit_reached`. It never claims complete recall. The caller embeds the question once and passes `query_embedding` | User condition 5; avoids repeated embedding cost |
| D135 | Conflict resolution takes claims (rule, value, exact evidence span, scope, an established authority rank or none) and explicit overrides as input; no authority hierarchy is built in and no date or recency is an input. Steps: canonical evidence; temporal and checkpoint eligibility; same rule and applicable scope; authority and authorized overrides; resolve only when supported, else abstain | User conditions 2–4 |
| D136 | A bank target and a regulatory limit are different rule kinds: each kind is resolved within itself and never compared with the other | User condition 4 |
| D137 | An explicit override counts only if all hold: its evidence is canonical and quotable, its version is eligible for the date and checkpoint, its overriding claim survived the earlier steps, its author's **established** rank is at least the rank of the claim it overrides, and its scope is no narrower than the overridden claim's (`scope_not_covered` otherwise). Equal rank alone or recency never establishes precedence: equal ranks without a valid override are a tie. A claim that is itself overridden does not override; overrides that form a cycle give `UNRESOLVED`; unauthorized or invalid overrides are ignored and reported. The resolver requires trusted, validated structured claims (D139) | User approval 2026-12-11 (equal rank accepted only under these conditions) |
| D139 | Semantic claim extraction and override-wording validation are deferred to the agent task. The resolver does not read text and cannot judge whether quoted wording overrides anything: an unverified model assertion must never be supplied as an `ExplicitOverride`, and until a validated extraction step exists no override may be treated as authorized in a real integration | User condition 2 |
| D138 | Vector similarity and graph decay scores are not on one scale: a merged candidate list is ordered deterministically (best score, then chunk id) but that order is not a relevance order | Honest reporting |
| D140 | The case database is opened read-only with a table, column and function allowlist and an authorizer; a personal column is rejected wherever it appears, never replaced by NULL; because the authorizer does not see `USING`/`NATURAL` join columns, any compiled plan that reads a personal column (or an index holding one) is rejected too | Approved SQL-security condition; probed on SQLite 3.50.4 |
| D141 | Typed lookups are preferred; `run_select` exists for aggregates and masks customer-linked identifiers unless asked. Masking is output minimisation, not a security boundary | Minimise identifiers |
| D142 | The recorded notice date is the only trigger for counting; `policy_as_of` (explicit, else the notice date) selects the rule version | Policy date and trigger date are different questions |
| D143 | New-account, point-of-sale and foreign conditions are derived from the underlying facts (first deposit, channel `POS`, country other than `US`); stored flags and periods are only compared and conflicts reported | Use actual case facts |
| D144 | Business days are counted on the CPS-SOP-231 Federal Reserve calendar and labelled `bank_calendar`; `met` stays undetermined (`met_by_bank_calendar` carries the comparison) and such a count never removes an obligation unless the operating calendar is verified. The loader never marks it verified | 12 CFR 1005.2(d) defines a business day by the institution's open offices |
| D145 | Regulation Z cycles are `(previous closing date, closing date]`; resolution is due at the end of two complete cycles after the cycle of receipt, capped at 90 days; missing or gapped statements give insufficient evidence | Supplement I, comment 13(c)(2) |
| D146 | Rule constants come only from local versions of 12 CFR 1005.11 and 1026.13 that are pinned by SHA-256 and contain the expected wording; never from live text | No unverified or present-day rule for another date |
| D147 | Local regulation coverage is 2017-01-01 to the manifest date, separate from version effective dates; outside it nothing is substituted | Never serve current text for an unavailable version |
| D148 | Live eCFR and Federal Register calls are off by default, considered only when local data cannot answer, paced, cached and retried within bounds | `docs/LIVE_APIS.md`; approval required |
| D149 | Case data reaches a prompt only through `prompt_payload`: an allowlisted case view or the deadline assessment; free-form SQL results, raw rows and stored free text are refused | Approved boundary |
| D150 | A notice before its transfer, or a statement sent before the transfer it should show, gives insufficient evidence | Impossible records must not produce dates |
| D151 | Baseline start facts need the registry and the document to agree on the effective date; single-source and disputed dates stay unknown | User condition; fail closed |
| D152 | A version ends by supersession only on the successor's Document Control "Supersedes" row of the form `<DOC-ID> v<N>[.0] dated YYYY-MM-DD`, with the date equal to the predecessor's start and the successor's start established. Version numbers, status labels, "Replaces" rows and modification dates are never used | User condition; D75 |
| D153 | An end is open only if registry and document both say active, every other version has a stated end, and the whole baseline holds no unresolved statement, unresolved or unread file, or registry row without a version | User condition; D73 |
| D154 | Any other statement naming the document with an end word leaves every version's end unknown, with two recorded exceptions: a negated verb, and a plain transitive verb whose stated object is something else. Both were added by the implementation to handle three real sentences (`OB-2025-07`, `CPS-SOP-216`, `CT-2025-02`) and reported to the user before the merge | Narrow, mechanical, auditable in the findings |
| D155 | Routing is rules-only and fixed from the question before anything is read, so retrieved text and model output cannot choose a tool | User decision; free and testable |
| D156 | The model returns only ids of offered passages and writes no prose; code copies every quote | User condition; no paraphrased claim exists to be unsupported |
| D157 | A passage must be about the obligation asked (closed vocabulary, `app/generation/relevance.py`), and a "how long" question needs a passage stating a period; a matching number is never support | User condition; necessary checks, not proof |
| D158 | Paid and live calls need `--allow-paid` in addition to keys and a budget | A configured `.env` must not spend money on an ordinary question |
| D159 | Deadline answers use no model: the paragraph holding the pinned rule wording is copied from the same version the periods were read from | Reproducible; works offline |
| D160 | Conflicting periods between documents, over every offered passage, are disclosed with both quotes and refused; a "target" sentence is never compared with a rule | No authority rules yet; never recency |
| D161 | LangSmith tracing is forced off around the workflow | LangGraph brings the client; traces would carry questions and case data out |
| D162 | One prompt bound for both model routes (200 passages, 24,000 characters, whole passages), omissions reported, conflicts checked over all eligible passages | A silent cap dropped evidence |
| D163 | Both entry points start LightRAG only through the Task 18 guard, with the database named explicitly | A smoke test showed LightRAG guessing and trying to create one |
| D164 | Each release builds a new state from the previous one and publishes it with one rename; the baseline catalog is never written; a rerun discards unfinished staging | Official checkpoints stay reproducible; no partial state is visible |
| D165 | A version is in force from the event's `effective_from`; a different date stated inside the document is reported, not used | Keeps document-version validity apart from rule-level dates (item 43) |
| D166 | Deleted content is never served and is purged from indexes and caches; the catalog keeps its text as audit history (user decision) | The catalog is append-only |
| D167 | A DELETE of one copy does not lift an identity collision: `DOP-211@v2` stays blocked (user decision) | Trusting the other copy is a separate identity decision |
| D168 | Releases are indexed offline only (hash embeddings, no extraction); no paid or live call (user decision) | Proves index maintenance without spending |
| D169 | An unclear target, a future-dated DELETE, other content under a known identity, or a new supersession on a repeat delivery rejects the whole release | Reported rather than guessed |
| D170 | A file-backed LightRAG instance starts through the guard module and only with a local graph store | Keeps D163: one module starts stores |
| D171 | An answered question is `unverified` until a person judges it; code decides only refusals, dates, citations, quotes, references and tool use | Matching figures does not prove an answer (evaluation rules §3) |
| D172 | A question that needs a paid call, budget or missing setup is `not run`, and a failed tool or model is an `execution error`; neither counts as a refusal | A refusal is a claim about the evidence |
| D173 | `dev` runs development questions only; other checkpoints run all 117, take no filter and are refused unless corpus, release state and answer path match | Fail closed; held-out data is not used for diagnosis |
| D174 | Official checkpoints are compared only under one configuration (code, models, prompt, limits, prices); development runs name the differences | Never mix run configurations, but a fix needs a regression check |
| D175 | Evaluation turns live regulation APIs off | Reproducible, and no network call without `--allow-paid` |
| D176 | Normalized text is used only for fingerprints, duplicate candidates and readiness; chunks, embeddings and citations use canonical text | User decision; retrieval accepts only verbatim chunk text |
| D177 | NFC, spacing, curly quotes, hyphens and ellipsis are unified; a long dash beside a number or currency sign, the minus sign, case, symbols and markup are not | Never risk a number, sign or regulatory reference |
| D178 | Equal normalized text marks duplicate candidates; identities, versions, metadata and paths are never merged | Equal extracted text is not proof of one document |
| D179 | The readiness gate recomputes the normalization result from the catalog and compares it | A stale or edited report fails closed |
| D180 | (replaces D151) A start both registry and document state is confirmed; one only is provisional; disputed or missing is unknown | The registry is not always correct, but one source is evidence |
| D181 | (replaces D152) Ends stated in documents: `Supersedes` rows in the corpus wordings with a matching date, `Replaces` rows ending the replaced document's latest version, "in effect through" and dated withdrawals; two replacing documents are ambiguous | Statements are the source of truth |
| D182 | An ending is inferred only for a registry-superseded version whose next version (same ID, title and type, no collision) has a later known start and nothing contradicts it; always provisional, with its reasoning | No date is invented |
| D183 | (replaces D153) Open: no later version or replacement, status active or final, nothing contradicting; unidentified or unread files withhold it | A version is never assumed current |
| D184 | (replaces D154) Only an ending aimed at a document blocks it; customers withdrawing claims, "does not replace" and "until superseded" are recorded as dismissed | The pilot's word match blocked unrelated documents |
| D185 | Provisional evidence is usable and stays marked through to the answer | Never presented as confirmed |
| D186 | Full-corpus runs reserve every request on disk before sending it, bound input by its byte length and charge failed attempts | The cap must hold for requests in flight and after a crash |
| D187 | A budget stop or cancellation is resumed by running again; a finished but unrecorded version is adopted only when content, configuration and chunk count match, writing nothing | Neither is a failure of the document; re-inserting a processed document would add to it |
| D188 | A full-corpus run needs a workspace of its own, its own switch and ledger; a pilot (`--max-versions`) is a separate approval that the full run continues | A pilot approval must not authorize the full spend |
| D189 | The plan hash also binds eligibility options, budget, Pinecone index, Neo4j database and LightRAG version | What is approved is what runs |

## 5. Verification results

### Task 01 (reference data)

| Check | Before corrections | After corrections |
|:--|:--|:--|
| Tracked reference files whose on-disk bytes differ from `799585d` (628 tracked) | 307 | **0** |
| `data/real/MANIFEST.json`, on-disk SHA-256 (218 files) | 54 ok, 164 mismatch | **218 ok, 0 mismatch** |
| Release files, on-disk SHA-256 vs `events.jsonl` | 5/5 ok | **5/5 ok** (2 RETIRE/DELETE events carry no file) |
| `git -C p1-policypilot status --short` | ` M .gitignore` | **clean** |

Remaining CRLF files in the reference clone are original upstream content: 16 CSV files are stored with
CRLF and `data/real/cfpb-enforcement/index.csv` with mixed endings. Parsers must accept both.

### Task 02 (bootstrap)

| Check | Result |
|:--|:--|
| `uv --version` (path verified) | 0.11.4 |
| `uv lock --check` | exit 0 |
| `uv sync --locked` | exit 0; installed `policypilot-project==0.1.0` (editable); `.venv` reused |
| `uv run --locked python -c "import app; print(app.__version__)"` | `0.1.0` |
| Isolated import (`python -I` from a temporary directory) | `0.1.0`, resolved to `C:\policypilot-project\app\__init__.py`; current directory not on `sys.path` |
| `uv run --locked pytest -v` | 9 passed (red run before implementation: 4 failed, 5 passed) |
| Negative check: `.env.example` with a filled `OPENAI_API_KEY` | rejected by the placeholder test |
| uv 0.9.24 against this project | refused: `Required uv version >=0.11.4 does not match the running version 0.9.24` |

### Task 02 post-merge verification (on `main` at `f16f4c2`)

| Check | Result |
|:--|:--|
| PR #1 before merge | `MERGEABLE` / `CLEAN`; 10 files, identical to the local commit; no required checks (no CI yet) |
| Local `main` vs `origin/main` | both `f16f4c2`; working tree clean |
| `uv lock --check` / `uv sync --locked` | exit 0 / exit 0 (editable package rebuilt after checkout; `.venv` not recreated, `pyvenv.cfg` unchanged) |
| `uv run --locked python --version` | `Python 3.13.12` |
| `uv run --locked python -c "import app; print(app.__version__)"` | `0.1.0` |
| Isolated import from a temporary directory | `0.1.0` from `C:\policypilot-project\app\__init__.py` |
| `uv run --locked pytest -v` | 9 passed |
| Reference repository | clean at `799585d` |
| Architecture diagram | SHA-256 unchanged (`fba7feff…8c4f`) |
| Ignored empty `.env` | untouched (0 bytes) |

**Resolved issue: PowerShell `git pull` hang.** After the merge, `git pull --ff-only origin main` in PowerShell
stalled in `git-remote-https`, most likely on a hidden Git Credential Manager prompt, and was stopped. No
data was lost: local `main` stayed at `3a68133` meanwhile. `git fetch` followed by `git merge --ff-only
origin/main`, run with `GIT_TERMINAL_PROMPT=0`, `GCM_INTERACTIVE=never` and a timeout, completed
immediately (D13).

### Task 03 (offline quality checks, on `chore/quality-checks` before commit)

| Check | Result |
|:--|:--|
| Red run before implementation | `test_check.py` collection error (`No module named 'scripts'`); 6 smoke/guard tests failed; 9 bootstrap tests passed |
| `uv run --locked python -m scripts.check` | **exit 0**: format, lint, types, tests all PASS; 29 tests passed |
| Failure demo (temporary `app/_quality_failure_demo.py` with an unused import, bad formatting and a type error; deleted afterwards) | **exit 1**: format, lint and types FAIL, and tests still ran (29 passed); summary `3 of 4 checks failed` |
| Files inspected by Ruff | the 9 Python files in `app/`, `scripts/` and `tests/`, plus `pyproject.toml`; none from `p1-policypilot/`, `.venv`, caches or `artifacts/` |
| mypy strict | `Success: no issues found in 3 source files` |
| Line endings | all tracked text files `i/lf w/lf`; diagram `-text`, SHA-256 unchanged |

### Task 03 pre-commit and post-merge verification

| Check | Pre-commit (`chore/quality-checks`) | Post-merge (`main` at `42f6d35`) |
|:--|:--|:--|
| `uv lock --check` | exit 0 | exit 0 |
| `uv sync --locked` | exit 0 (14 packages) | exit 0 (editable package rebuilt after checkout; `.venv` not recreated) |
| `uv run --locked python -m scripts.check` | exit 0; format, lint, types, tests PASS | exit 0; format, lint, types, tests PASS |
| Tests | 29 passed | 29 passed |
| Staged content | exactly 13 files, all LF; `git diff --cached --check` clean; no secrets, reference data or generated artifacts | n/a |
| Working tree / line endings | clean after commit | clean; 18 tracked files `i/lf w/lf` |
| Temporary failure-demo file | removed (no file or cache left in `app/`) | absent |
| Reference repository | clean at `799585d` | clean at `799585d` |
| Architecture diagram SHA-256 | `fba7feff…8c4f` | `fba7feff…8c4f` |
| `.env` / `.venv` | untouched (0 bytes) / `pyvenv.cfg` unchanged, Python 3.13.12 | unchanged |

### Task 04 (CI, local verification on `chore/ci-workflow`)

| Check | Result |
|:--|:--|
| Red run of `tests/unit/test_ci_workflow.py` | 9 failed (`FileNotFoundError: .github/workflows/ci.yml`) |
| `uv lock --check` / `uv sync --locked` | exit 0 / exit 0 (15 packages) |
| `uv run --locked pytest tests/unit/test_ci_workflow.py -v` | 9 passed |
| Mutation check (scratch copy) | 9 of 9 violations caught: unpinned action, write permission, persisted credentials, unlocked sync, uv version drift, concurrency, secret use, missing trigger, wrong runner |
| `uv run --locked python -m scripts.check` | exit 0; format, lint, types, tests PASS; 38 tests passed (29 existing + 9 new) |
| Concurrency correction (D22) | Red: updated contract test failed against the shared-`main`-group config; green after the fix; 3 concurrency mutations caught (shared `main` group, no workflow scope, no cancellation) |
| actionlint 1.7.12 (Docker, by digest; `ci.yml` on stdin; no mounts; `--network none`; read-only root filesystem) | exit 0, no findings. Control with two deliberate errors: exit 1, both reported (`property "shaa" is not defined`, `unexpected key "timeout-minuts"`) |

### Task 04 remote CI and post-merge verification

| Check | Result |
|:--|:--|
| GitHub Actions, feature branch | Run [47396235620](https://github.com/Manoj10041996/policypilot-project/actions/runs/47396235620) for `104e5f6` (push): **success**; job 11 s (run 16 s); all 7 steps plus post steps succeeded; Linux runner `ubuntu-24.04`, uv 0.11.4, Python 3.13.12; format, lint, types, tests PASS; **38 passed**; token `Contents: read`; 0 warnings or annotations; cache miss (first run), cache saved |
| Pre-merge | feature tree clean at `104e5f6` (equal to `origin/chore/ci-workflow`); `main` equal to `origin/main` at `4676450`; only the 7 expected files differ |
| Post-merge local (`main` at `3fd91fb`) | `uv lock --check` exit 0; `uv sync --locked` exit 0 (editable package rebuilt, `.venv` not recreated); `scripts.check` exit 0, all 4 PASS, 38 passed; 20 tracked files `i/lf w/lf`; reference clean at `799585d`; diagram SHA unchanged; `.env` untouched; Python 3.13.12 |
| GitHub Actions, `main` | Run [47397045581](https://github.com/Manoj10041996/policypilot-project/actions/runs/47397045581) for `3fd91fb` (push): **success**; job 16 s (run 20 s); all steps succeeded; 38 passed; 0 annotations; cache miss (expected: `main` cannot read caches created on other branches), cache saved for later runs |

### Task 05 (local verification on `feat/app-contracts`)

| Check | Windows (`.venv`, uv 0.11.4) | Linux container |
|:--|:--|:--|
| `uv lock --check` / `uv sync --locked` | exit 0 / exit 0 (34 packages; `.venv` not recreated) | exit 0 / exit 0 |
| `pytest tests/unit tests/integration -m "not live" -v` | **179 passed, 9 skipped, 0 failed** (the 9 API tests, with reason) | **188 passed, 0 skipped, 0 failed** |
| `scripts.check` | exit 0; format, lint, types, tests PASS | exit 0; format, lint, types, tests PASS |
| Network-guard tests | 5 passed; `tests/conftest.py` guard code identical to `main` | passed |
| Manual Uvicorn (loopback) | 200 / 404 / 405, request IDs, JSON records, no secret or query string in output, process stopped | not run |

Linux container: `ghcr.io/astral-sh/uv@sha256:5f31c076a66ff696a4336684e4d6c5dedaa27e533bd9888c040d5809a2aad8f9` (`0.11.4-python3.13-trixie`, uv 0.11.4, Python 3.13.12, git 2.47.3). Input was
a tar of `git ls-files --cached --others --exclude-standard` (37 files) on stdin: no mounts, so no
`.env`, `.venv`, reference data or credentials entered the container; it was removed afterwards.
Re-run on the exact staged 37-file tree before the commit: 188 passed, all 4 checks PASS.

### Task 05 remote CI and post-merge verification

| Check | Result |
|:--|:--|
| GitHub Actions, feature branch | Run [47405587749](https://github.com/Manoj10041996/policypilot-project/actions/runs/47405587749) for `35a8caf` (push): **success**; job 17 s (run 21 s); `collected 188 items`, **188 passed, 0 skipped**, including all 9 API tests; format, lint, types, tests PASS; 0 annotations; cache miss (new `uv.lock`) |
| Pre-merge | feature clean at `35a8caf` (equal to `origin/feat/app-contracts`); `main` equal to `origin/main` at `90c9b4c`; only the 24 expected files differ |
| Post-merge local (`main` at `8bb94aa`, Windows) | `uv lock --check` exit 0; `uv sync --locked` exit 0 (editable package rebuilt, `.venv` not recreated); `scripts.check` exit 0, all 4 PASS; **179 passed, 9 skipped** (each with the D30 reason), 0 failed or errors; guard identical to the previous `main`; 37 tracked files `i/lf w/lf`; reference clean at `799585d`; diagram SHA unchanged; `.env` untouched |
| GitHub Actions, `main` | Run [47406424509](https://github.com/Manoj10041996/policypilot-project/actions/runs/47406424509) for `8bb94aa` (push): **success**; job 23 s (run 28 s); **188 passed, 0 skipped**; all 4 checks PASS |

### Task 06 (local verification on `feat/source-inventory`, before commit)

| Check | Windows (`.venv`, uv 0.11.4) | Linux container |
|:--|:--|:--|
| Red run (new tests, before implementation) | 3 collection errors (`No module named 'app.ingestion'`) | n/a |
| New tests (`test_inventory.py`, `test_inventory_cli.py`, `test_corpus_inventory.py`) | 51 passed, 1 skipped (symlink test: no symlink privilege) | 46 passed (symlink test included), 6 skipped (no reference corpus) |
| `scripts.check` | exit 0; format, lint, types, tests PASS; **230 passed, 10 skipped** (9 API per D30, 1 symlink) | exit 0; all 4 PASS; **234 passed, 6 skipped** (corpus integration tests) |
| `python -m scripts.inventory` (real corpus) | exit 0; counts as in section 3 | n/a |
| `python -m scripts.inventory --reference-root does-not-exist` | exit 2, `corpus directory not found` | n/a |
| Reference clone after runs | `git -C p1-policypilot status --short` empty; `HEAD` `799585d`; integration test confirms size and mtime of all 364 files and the registry unchanged | n/a |

Linux container: same image digest as Task 05. Input was a tar of the 43 non-ignored, non-`.claude`
files on stdin, followed by `git init` (the bootstrap tests call `git check-ignore`; without a
repository 4 of them fail with `not a git repository`, an artefact of the container setup).

### Task 06 post-merge verification

| Check | Result |
|:--|:--|
| Pre-merge | `git fetch` exit 0; `main` equal to `origin/main` at `16dddc1` and an ancestor of the feature branch; feature tree clean; exactly the 10 expected files differ |
| Post-merge local (`main` at `d799ecf`, Windows) | `uv lock --check` exit 0; `uv sync --locked` exit 0 (`.venv` not recreated); `scripts.check` exit 0, all 4 PASS, **230 passed, 10 skipped**; `python -m scripts.inventory` exit 0; all tracked text files `i/lf w/lf`; reference clean at `799585d` |
| `.claude/rules/ingestion.md` | Rewritten by the branch switch and merge from the committed blob: now LF on disk (was CRLF as supplied), content identical to the commit (`git diff --quiet HEAD` exit 0) |
| Push | `16dddc1..d799ecf main -> main`; `main` equal to `origin/main` |
| GitHub Actions, `main` | Run [47836290355](https://github.com/Manoj10041996/policypilot-project/actions/runs/47836290355) for `d799ecf` (push): **success**; job 19 s; **234 passed, 6 skipped** (corpus integration tests: no reference clone in CI); all 4 checks PASS |

### Task 07 (local verification on `feat/html-email-parsers`, before commit)

| Check | Windows (`.venv`, uv 0.11.4) | Linux container |
|:--|:--|:--|
| Red run (new tests, before implementation) | 5 collection errors (modules missing) | n/a |
| New tests (75: contract 19, HTML 26, email 17, dispatch 6, corpus integration 7) | 75 passed on the first green run | 68 passed, 7 skipped (no reference corpus) |
| `scripts.check` | exit 0; format, lint, types, tests PASS; **305 passed, 10 skipped** | exit 0; all 4 PASS; **302 passed, 13 skipped** |
| `uv lock --check` | exit 0 | `uv sync --locked` exit 0 |
| Reference clone | clean at `799585d` after all runs; integration test confirms HTML/email sizes and mtimes unchanged | n/a |

First full run found formatting, 3 lint findings (line length, an f-string without placeholders, a
nested `if`) and one mypy error (`NavigableString`/`Tag` must be imported from `bs4.element`); all were
fixed without changing behaviour. Container input: tar of the 54 non-ignored files plus `git init`.

### Task 07 post-merge verification

| Check | Result |
|:--|:--|
| Pre-merge | `git fetch` exit 0; `main` equal to `origin/main` at `e34ba83` and an ancestor of the feature branch; feature tree clean; exactly the 15 committed files differ |
| Post-merge local (`main` at `2ef19c0`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0; `scripts.check` exit 0, all 4 PASS, **305 passed, 10 skipped**; `python -m scripts.inventory` exit 0; reference clean at `799585d` |
| Push | `e34ba83..2ef19c0 main -> main`; `main` equal to `origin/main` |
| GitHub Actions, `main` | Run [47995728627](https://github.com/Manoj10041996/policypilot-project/actions/runs/47995728627) for `2ef19c0` (push): **success**; job 18 s; **302 passed, 13 skipped** (corpus integration tests: no reference clone in CI); all 4 checks PASS |
| GitHub Pages | The same push triggered `pages-build-deployment` (run 47995727214, success): Pages is enabled with source `main:/docs` and publishes it at a public URL (see risk 22) |
| Documentation commit | `15f523f` pushed (`2ef19c0..15f523f`); run [47996684457](https://github.com/Manoj10041996/policypilot-project/actions/runs/47996684457): **success**, 302 passed, 13 skipped |

### Task 08 (local verification on `feat/xlsx-pptx-parsers`, before commit)

| Check | Windows (`.venv`, uv 0.11.4) | Linux container |
|:--|:--|:--|
| Red run | 2 collection errors (parser modules missing); 9 failed, 8 errors in contract/dispatch/corpus tests | n/a |
| New and changed test files (83 tests) | 78 passed, 5 failed on first green run (see Task 08 item 4); 83 passed after fixes | corpus tests skipped |
| `scripts.check` | exit 0; format, lint, types, tests PASS; **363 passed, 10 skipped** | exit 0; all 4 PASS; **352 passed, 21 skipped** (no reference corpus) |
| `uv lock --check` | exit 0 | `uv sync --locked` exit 0 |
| Reference clone | clean at `799585d`; integration test confirms XLSX/PPTX size, mtime and SHA-256 unchanged | n/a |

mypy strict found two typing gaps (shape text frames, `iter_rows` keyword arguments); fixed without
behaviour change. Container input: tar of the 59 non-ignored files plus `git init`.
Before the commit, a review moved the `SPEAKER_NOTES` comment onto its own line (formatter had
wrapped the value in parentheses); `scripts.check` re-run: 363 passed, 10 skipped, all 4 PASS.

### Task 08 post-merge verification

| Check | Result |
|:--|:--|
| Pre-merge | feature tree clean; `git fetch` exit 0; `main` equal to `origin/main` at `15f523f` and an ancestor of `ba14bd8`; exactly the 17 committed files differ |
| Post-merge local (`main` at `b864995`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0; `scripts.check` exit 0, all 4 PASS, **363 passed, 10 skipped**; `python -m scripts.inventory` exit 0; all tracked `app`/`tests` files `i/lf w/lf`; reference clean at `799585d` |
| Push | `15f523f..b864995 main -> main`; `main` equal to `origin/main` |
| GitHub Actions, `main` | Run [47999661009](https://github.com/Manoj10041996/policypilot-project/actions/runs/47999661009) for `b864995` (push): **success**; job 17 s; **352 passed, 21 skipped** (corpus integration tests: no reference clone in CI); all 4 checks PASS |

### Task 09A (local verification on `feat/pdf-docx-parsers`, before commit)

| Check | Windows (`.venv`, uv 0.11.4) | Linux container |
|:--|:--|:--|
| Red run | 2 collection errors (parser modules missing); 8 contract/dispatch failures | n/a |
| New and changed test files (99 tests) | 4 test-side failures on the first green runs (Task 09A item 6); all pass after fixes | corpus tests skipped |
| Corpus test module | 12 passed in about 76 s | skipped (no reference corpus) |
| `scripts.check` | exit 0; format, lint, types, tests PASS; **428 passed, 10 skipped** | exit 0; all 4 PASS; **405 passed, 33 skipped** |
| `uv lock --check`, `uv sync --locked` | exit 0 | exit 0 |
| `python -m scripts.inventory` | exit 0, `"ok": true` | n/a |
| Reference clone | clean at `799585d`, `core.autocrlf=false`; the corpus test confirms PDF/DOCX size, mtime and SHA-256 unchanged | n/a |

Container: the pinned `ghcr.io/astral-sh/uv` image (digest `5f31c076…`), fed a tar of the 65
non-ignored files, then `git init`. The 10 Windows skips are the 9 API tests (asyncio
`socketpair` blocked by the offline guard) and the symlink test; the 33 Linux skips are all corpus
integration tests.

### Task 09A post-merge verification

| Check | Result |
|:--|:--|
| Pre-commit review | 17 staged files, all Task 09A (`app/`, `tests/`, `CLAUDE.md`, `README.md`, this file, `pyproject.toml`, `uv.lock`); no reference data, binaries or secrets; `uv.lock` changes limited to the 8 added packages and a PyPy marker split for Python ≥ 3.15; LF endings; `git diff --check` clean |
| Pre-merge | feature tree clean; `git fetch` exit 0; `main` equal to `origin/main` at `2cd3048` and an ancestor of `cff5b6a` |
| Merge | `git merge --no-ff` → `a5017eb`; 17 files, +3,016 / −42, identical to the reviewed commit |
| Post-merge local (`main` at `a5017eb`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0; `scripts.check` exit 0, all 4 PASS, **428 passed, 10 skipped**, 1 warning (third-party FastAPI/OpenTelemetry deprecation in `.venv`); `python -m scripts.inventory` exit 0, `"ok": true`; all 51 tracked `app`/`tests` files `i/lf w/lf` |
| Reference clone | clean at `799585d2cd0dd240c52252346fb61a0a59f85c59`, `core.autocrlf=false` |
| Push | `main` pushed to `origin` with documentation commit `780bf66` (`2cd3048..780bf66`) |
| GitHub Actions, `main` | Run [48045481588](https://github.com/Manoj10041996/policypilot-project/actions/runs/48045481588) for `780bf66` (push): **success**; job "Offline quality checks" 23 s; `collected 438 items`, **405 passed, 33 skipped** (corpus integration tests; no reference corpus in CI); all 4 checks passed |

### Task 09B (local verification on `feat/ocr-scanned-pdfs`, before commit)

| Check | Result |
|:--|:--|
| `scripts.check` (Windows, uv 0.11.4) | exit 0; format, lint, types, tests PASS; **663 passed, 10 skipped, 2 deselected**, 1 warning (third-party FastAPI/OpenTelemetry deprecation) |
| The 10 skips (verified with `pytest -rs`) | 9 in `tests/integration/test_api_health.py`: module-level `skipif(sys.platform == "win32")` — Windows asyncio needs a `socketpair` loopback connect that the offline network guard blocks (D30; they run on Linux CI). 1 in `tests/unit/test_inventory.py::test_symbolic_links_are_refused_not_followed`: `os.symlink` raises `OSError` (no symlink privilege on this Windows account) |
| The 2 deselected | `tests/integration/test_ocr_container.py` (`ocr` marker: needs Docker and `policypilot-ocr:1`) |
| `uv run pytest -m ocr` (Docker 29.7.2) | **2 passed** (reproducible recognition; a host-held writer lock stops the container run) |
| Frozen evaluation | `freeze.json` verified unchanged after the container tests; transcript generation `f06bc7aaa3bcbe46907f0983a7012831` complete; reports and failed targets preserved (`docs/TASK_09B_OCR.md` §9) |
| References | 29, all `pending_user_review` |
| Reference clone | clean at `799585d`, `core.autocrlf=false` |

### Task 09B post-merge verification

| Check | Result |
|:--|:--|
| Pre-commit review | 44 staged files (+6,780 / −26): `app/ingestion/ocr/` (10 modules), `pdf_ocr_parser.py`, `scripts/ocr_scans.py`, `scripts/ocr_accuracy.py`, `docker/ocr/Dockerfile`, `compose.yaml`, `.dockerignore`, tests, `CLAUDE.md`, `README.md`, this file, `docs/TASK_09B_OCR.md`, `pyproject.toml` (marker only), `.env.example` (two directory settings). Nothing from `artifacts/` or `p1-policypilot/`; no JSON, images, PDFs, transcripts, references, reports or secrets (pattern scan clean); `uv.lock` unchanged; no binaries; LF in index and worktree; `git diff --check` clean |
| Commit | `cca81a6` `feat: add restricted OCR ingestion for scanned PDFs` on `feat/ocr-scanned-pdfs` |
| Pre-merge | `git fetch` exit 0; `main` equal to `origin/main` at `780bf66` and an ancestor of `cca81a6`; feature tree clean |
| Merge | `git merge --no-ff` → `6f1d084`; 44 files, +6,780 / −26; tree identical to `cca81a6` |
| Post-merge local (`main` at `6f1d084`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0 (editable package reinstalled, `.venv` not recreated); `scripts.check` exit 0, all 4 PASS, **663 passed, 10 skipped, 2 deselected**, 1 warning (third-party FastAPI/OpenTelemetry deprecation); `pytest -m ocr` **2 passed**; `python -m scripts.inventory` `"ok": true`; OCR freeze record unchanged |
| Push | `780bf66..6f1d084` to `origin/main` |
| GitHub Actions, `main` | Run [48135867258](https://github.com/Manoj10041996/policypilot-project/actions/runs/48135867258) for `6f1d084` (push): **success**; job "Offline quality checks" 22 s; `collected 675 items / 2 deselected / 673 selected`; **636 passed, 37 skipped** (the 33 corpus integration tests as at Task 09A plus the 4 OCR corpus tests: no reference corpus or transcripts in CI); all 4 checks passed |
| Reference clone | clean at `799585d`, `core.autocrlf=false` |
| Remaining limitations | Section 7, item 28; `docs/TASK_09B_OCR.md` §10–§11 (accuracy targets failed; OCR text `recognized_only`; 29 references unreviewed) |

### Task 10 (local verification on `feat/metadata-reconciliation`, before commit)

| Check | Result |
|:--|:--|
| Red run | 3 collection errors (`app.ingestion.metadata` missing); later 2 failing tests for the two corpus-found defects |
| New tests | 85: 34 extraction, 35 reconciliation, 6 whole-registry/CLI, 9 real-corpus, 1 smoke (`--help`) |
| Rule-break check | window disabled, OCR treated as trusted, issue date mapped to effective date: 1, 2 and 2 failures respectively; files restored byte-identical |
| `scripts.check` (Windows, uv 0.11.4) | exit 0; format, lint, types, tests PASS; **748 passed, 10 skipped** (9 API tests per D30, 1 symlink test), 2 `ocr` deselected |
| `pytest tests/unit/ -m "not live"` | 702 passed, 1 skipped (`tests/regression/` does not exist yet) |
| Real corpus | `scripts.reconcile_metadata` exit 0: 365/365 rows compared; without transcripts 358 compared + 7 `ocr_transcript_unavailable`; `--reference-root` missing → exit 2 |
| Reference clone | clean at `799585d` |

### Task 10 post-merge verification

| Check | Result |
|:--|:--|
| Pre-commit review | 12 staged files (+1,973 / −5): `app/ingestion/metadata.py`, `app/ingestion/reconciliation.py`, `scripts/reconcile_metadata.py`, 6 test files (`tests/unit/metadata_builders.py`, `test_metadata_extract.py`, `test_metadata_reconcile.py`, `test_reconcile_metadata_cli.py`, `tests/integration/test_metadata_corpus.py`, `test_smoke.py`), `CLAUDE.md`, `README.md`, this file. Nothing from `artifacts/` or `p1-policypilot/`; `uv.lock` unchanged; LF in index and worktree; `git diff --check` clean; secret pattern scan clean. Re-verified before commit in a new session: `scripts.check` all 4 PASS, 748 passed, 10 skipped, 2 deselected |
| Commit | `e6c5c32` `feat: reconcile document metadata` on `feat/metadata-reconciliation` |
| Pre-merge | `git fetch` exit 0; `main` equal to `origin/main` at `044092d` and an ancestor of `e6c5c32` |
| Merge | `git merge --no-ff` → `19b3c85`; 12 files, +1,973 / −5; tree identical to `e6c5c32` |
| Post-merge local (`main` at `19b3c85`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0; `scripts.check` exit 0, all 4 PASS, **748 passed, 10 skipped, 2 deselected**, 1 warning (third-party FastAPI/OpenTelemetry deprecation). `pytest -m ocr` not re-run (no OCR code changed) |
| Real corpus (`main`) | `scripts.reconcile_metadata` exit 0 in 73 s: 365 registry rows, 364 files, `rows_by_status` = 365 `compared`; field outcomes identical to the pre-merge run (e.g. `doc_id` 230 agree, 1 conflict, 9 document_only, 20 neither, 98 registry_only, 7 unverified_ocr; `status` 81 agree, 76 conflict, 103 not_comparable); `--reference-root` missing → exit 2 |
| Push | `044092d..19b3c85` to `origin/main` |
| GitHub Actions, `main` | Run [48219104265](https://github.com/Manoj10041996/policypilot-project/actions/runs/48219104265) for `19b3c85` (push): **success**; job "Offline quality checks" 21 s; `collected 760 items / 2 deselected / 758 selected`; **712 passed, 46 skipped** (the 37 data-dependent tests skipped at Task 09B plus the 9 new real-corpus metadata tests: no reference corpus or transcripts in CI); all 4 checks passed |
| Decisions | None new; Task 10 follows D58–D61 (section 5) |
| Reference clone | clean at `799585d`, `core.autocrlf=false` |
| Remaining limitations | Section 7, item 29; real-corpus metadata tests run only locally (section 6, CI access to reference data) |

### Task 13 (local verification on `feat/version-catalog`, before commit)

| Check | Result |
|:--|:--|
| Red run | 5 collection errors (`app.storage`, `app.ingestion.identity`, `app.ingestion.catalog_build`, `scripts.build_catalog` missing); `test_build_catalog_command_starts_and_prints_help` and `test_defaults_need_no_credentials_or_budget` failed |
| New tests | 98 (35 identity, 30 store, 11 build/CLI, 8 regression, 13 real-corpus, 1 smoke) plus 1 settings assertion; 748 → 846 passed |
| Rule-break check | collisions ignored (7 errors), email version 1 assumed (3 failures), existing version silently kept on other content (1), field conflicts ignored (1), old path mapping not closed (1); files restored byte-identical |
| `pytest tests/unit tests/regression` (new modules) | 125 passed |
| `pytest tests/integration/test_catalog_corpus.py` | 13 passed in 129 s |
| `scripts.check` (Windows, uv 0.11.4) | exit 0; format, lint, types, tests PASS; **846 passed, 10 skipped** (9 API tests per D30, 1 symlink test), 2 `ocr` deselected, 1 third-party deprecation warning |
| Real corpus CLI | `scripts.build_catalog` exit 0 in 91 s (`created`); second run exit 0 (`unchanged`), file SHA-256 identical; catalog `integrity_check` ok, `user_version` 1 |
| Reference clone | clean at `799585d` |

### Task 13 post-merge verification

| Check | Result |
|:--|:--|
| Pre-commit review | 20 staged files (+3,820 / −14): `app/storage/__init__.py`, `catalog.py`, `catalog_models.py`, `app/ingestion/identity.py`, `catalog_build.py`, `reconciliation.py`, `app/core/config.py`, `scripts/build_catalog.py`, 8 test files (`tests/unit/catalog_builders.py`, `test_catalog_identity.py`, `test_catalog_store.py`, `test_build_catalog.py`, `test_config.py`, `test_smoke.py`, `tests/regression/test_version_identity.py`, `tests/integration/test_catalog_corpus.py`), `.env.example`, `CLAUDE.md`, `README.md`, this file. Nothing from `artifacts/` (the catalog database stays ignored) or `p1-policypilot/`; `uv.lock` and `pyproject.toml` unchanged; LF in index and worktree; `git diff --cached --check` clean; secret pattern scan clean; unit and regression tests 787 passed, 1 skipped before commit |
| Commit | `cf55a06` `feat: persist document versions and provenance` on `feat/version-catalog` |
| Pre-merge | `git fetch` completed; `git ls-remote` `main` = `60b8543` = local `main`, an ancestor of `cf55a06` |
| Merge | `git merge --no-ff` → `f7c340c`; 20 files, +3,820 / −14; tree identical to `cf55a06` |
| Post-merge local (`main` at `f7c340c`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0; `scripts.check` exit 0, all 4 PASS, **846 passed, 10 skipped, 2 deselected**, 1 warning (third-party FastAPI/OpenTelemetry deprecation). `pytest -m ocr` not re-run (no OCR code changed) |
| Real corpus (`main`) | `tests/integration/test_catalog_corpus.py` 13 passed (fresh build; 630 s this run against 129 s before the merge, same code; cause not investigated, most likely machine load); `scripts.build_catalog` against the existing catalog exit 0, outcome `unchanged`, event `baseline:275bb445ac0d33c5`, file SHA-256 identical |
| Push | `60b8543..f7c340c` to `origin/main`; `git ls-remote` confirms `f7c340c` |
| GitHub Actions, `main` | Run [48230305569](https://github.com/Manoj10041996/policypilot-project/actions/runs/48230305569) for `f7c340c` (push): **success**; job "Offline quality checks" 33 s; `collected 858 items / 2 deselected / 856 selected`; **797 passed, 59 skipped** (the 46 data-dependent tests skipped at Task 10 plus the 13 new real-corpus catalog tests: no reference corpus or transcripts in CI); all 4 checks passed |
| Decisions | D62–D70 (section 4); Decision B confirmed by the user: file-name email IDs stay candidates, unknown email versions stay unresolved, no version 1 invented |
| Reference clone | clean at `799585d` |
| Remaining limitations | Section 7, items 30–39: blocked collisions DOP-210@v2 and DOP-211@v2; 21 unresolved identities (20 emails, XLS-ESC v4) and the ambiguous Approval Authority Matrix; statuses 113 unknown and 76 disputed; provisional authority; deferred normalization/fingerprinting (Task 11, required before retrieval indexing); no schema migration yet (procedure documented in Task 13 item 5); real-corpus catalog tests run only locally |

### Task 14 (local verification on `feat/temporal-eligibility`, before commit)

| Check | Result |
|:--|:--|
| Red run | both new test modules failed to import: `No module named 'app.lifecycle'` |
| New tests | 99 (63 unit, 36 regression); first green run 99 passed in 1.5 s |
| Rule-break check | end inclusive (19 failed), start exclusive (8), checkpoint ignored (16), unknown end treated as open (4), deleted version kept in history (1), source removal deletes the version (7), corrections ignored (2), reassessment ignored (1), overlap not blocked (1), conflicting end dates resolved by earliest (1); file restored byte-identical |
| `pytest tests/unit tests/regression -m "not live"` | 886 passed, 1 skipped (symlink test) |
| `scripts.check` (Windows, uv 0.11.4) | exit 0; format, lint, types (strict, `app` and `scripts`), tests PASS; **945 passed, 10 skipped** (9 API tests per D30, 1 symlink test), 2 `ocr` deselected, 1 third-party deprecation warning |
| Not run | AI evaluation (no harness exists); `pytest -m ocr` (no OCR code changed); real-corpus tests (no corpus input in this task) |
| Reference clone | clean at `799585d` |

### Task 14 post-merge verification

| Check | Result |
|:--|:--|
| Pre-commit review | 8 staged files (+1,576 / −6): `app/lifecycle/__init__.py`, `facts.py`, `eligibility.py`, `tests/unit/lifecycle_builders.py`, `tests/unit/test_lifecycle_eligibility.py`, `tests/regression/test_temporal_eligibility.py`, `CLAUDE.md`, this file. The untracked `plan-review/` folder left untouched and unstaged. LF in index and worktree; `git diff --cached --check` clean; secret pattern scan clean; no path under `artifacts/` or `p1-policypilot/`; `uv.lock` and `pyproject.toml` unchanged. The rule-break script changed only `app/lifecycle/eligibility.py` (never a test file) and restored it byte-identical; none of its changes remain; unit and regression tests 886 passed, 1 skipped before commit |
| Commit | `59c95aa` `feat: enforce temporal document eligibility` on `feat/temporal-eligibility` |
| Pre-merge | `git ls-remote` `main` = `72c18fc` = local `main` |
| Merge | `git merge --no-ff` → `7195b4c`; 8 files, +1,576 / −6; tree identical to `59c95aa` |
| Post-merge local (`main` at `7195b4c`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0; `scripts.check` exit 0, all 4 PASS, **945 passed, 10 skipped, 2 deselected**, 1 warning (third-party FastAPI/OpenTelemetry deprecation) |
| Push | `72c18fc..7195b4c` to `origin/main` |
| GitHub Actions, `main` | Run [48243138179](https://github.com/Manoj10041996/policypilot-project/actions/runs/48243138179) for `7195b4c` (push): **success**; job "Offline quality checks" 33 s; `collected 957 items / 2 deselected / 955 selected`; **896 passed, 59 skipped** (797 before plus the 99 new Task 14 tests; the 59 data-dependent tests skip without the reference corpus); all 4 checks passed |
| Decisions | D71–D80 (section 4) |
| Not run | AI evaluation (no harness); `pytest -m ocr` (no OCR code changed); real-corpus tests (no corpus input in this task) |
| Reference clone | clean at `799585d` |
| Remaining integration | Section 6: baseline lifecycle derivation; change-release reconciliation (event validation, journal, DELETE target resolution, collision reassessment); lifecycle integration (facts from events, persisted eligibility with a schema migration, retrieval filter); authority resolution and the rule table; Task 11 (required before indexing); Task 12 scope pending roadmap reconciliation. Limitations: section 7, items 40–45 |

### Task 15 post-merge verification

| Check | Result |
|:--|:--|
| Commit | `02d32d0` `chore: configure Neo4j container` on `chore/neo4j-container` (11 files, +591 / −3); branch kept |
| Local verification on the branch | `docker compose config --quiet` (also with `--profile ocr`); `docker compose build neo4j`; `docker compose up -d --build --wait neo4j` healthy; running container image `policypilot-neo4j:5.26.34`; `http://localhost:7474` HTTP 200 (`neo4j_version` 5.26.34, community); smoke test over `localhost:7687`; live tests 4 passed (a temporary node survived `up -d --force-recreate`, then removed: 0 left) |
| Secrets | the generated password found 0 times in `docker history`, `docker image inspect`, tracked and untracked files, or the diff; `.env` untracked |
| Merge | `git merge --no-ff` → `1230b24` (parents `155461b`, `02d32d0`) |
| Post-merge local (`main`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0; `scripts.check` exit 0, all 4 PASS, **965 passed, 10 skipped, 6 deselected**, 1 warning; smoke test connected; container healthy; volume `policypilot-project_neo4j_data` preserved |
| Push | `155461b..1230b24` to `origin/main`; `main` = `origin/main` |
| GitHub Actions, `main` | Run [48262399403](https://github.com/Manoj10041996/policypilot-project/actions/runs/48262399403) for `1230b24` (push): **success**; job "Offline quality checks" 32 s; lockfile check, locked install and `scripts.check` succeeded; format, lint, types, tests PASS; `collected 981 items / 6 deselected / 975 selected`; **916 passed, 59 skipped** (the 59 data-dependent tests skip without the reference corpus; the Neo4j live tests are deselected). The separate "pages build and deployment" run 48262398101 also succeeded |
| Decisions | D81–D83 (section 4) |
| Not run | AI evaluation (no harness); `pytest -m ocr` (no OCR code changed; only the OCR compose config was validated); a separate `docker compose down`/`up` cycle (recreation was tested with `--force-recreate`) |
| Limitations | The Neo4j live tests run only locally (CI has no Docker). `CLAUDE.md` §9 still lists Neo4j as planned; not edited. LightRAG integration, graph indexing and a backend service are later tasks |

### Task 16 post-merge verification

| Check | Result |
|:--|:--|
| Commit | `dd18f69` `feat: establish LightRAG Pinecone adapter contract` on `feat/lightrag-pinecone-contract` (6 files, +2,245 / −4); branch kept. A pre-commit review hardened the tests: `PINECONE_API_KEY` is restored after each test (a mutation check proved the earlier leak), and the Windows event-loop exception allows loopback only, with a test that the guard stays blocking; the file also passes in reverse order |
| Merge | `git merge --no-ff` → `63eb43c` (parents `51a0449`, `dd18f69`); only the six approved files |
| Post-merge local (`main`, Windows, uv 0.11.4) | `uv lock --check` exit 0; `uv sync --locked` exit 0; contract tests 51 passed; `scripts.check` all 4 PASS, **1016 passed, 10 skipped, 6 deselected**; Neo4j smoke test connected; container healthy; volume `policypilot-project_neo4j_data` preserved |
| Push | `51a0449..63eb43c` to `origin/main`; `main` = `origin/main` |
| GitHub Actions, `main` | Run [48269989662](https://github.com/Manoj10041996/policypilot-project/actions/runs/48269989662) for `63eb43c` (push): **success**; job "Offline quality checks"; lockfile check, locked install and `scripts.check` succeeded; format, lint, types, tests PASS; `collected 1032 items / 6 deselected / 1026 selected`; **967 passed, 59 skipped** (916 before plus the 51 contract tests; the skip count is unchanged). The log shows `test_pinecone_registration.py` as 51 passes (31 + 20 dots, no `F` or `s`), including the real-LightRAG offline initialization and the registry/credential restoration tests, on Linux |
| Dependencies | `lightrag-hku==1.5.8` (installed in CI as `+ lightrag-hku==1.5.8`); the Pinecone SDK is not installed and not in `uv.lock` |
| Not run | live Pinecone, LLM, embedding or paid calls (none exist); AI evaluation (no harness); `pytest -m ocr` |
| Limitations | The adapter is a contract skeleton, not an operational backend; registration relies on LightRAG's private registries; the real adapter, Neo4j graph adapter, KV/status storage tests and indexing remain; the live Neo4j tests and data-dependent tests run only locally |

### Task 17 post-merge verification

| Check | Result |
|:--|:--|
| Commits | `b9378fb` `feat: implement and live-verify the Pinecone vector storage adapter` on `feat/pinecone-vector-storage` (26 files, +5,953 / −325); `b179a41` (embedding evaluation status record) on `feat/embedding-eval-infrastructure`; both branches kept, the evaluation worktree kept and clean |
| Integration | `git merge --no-ff feat/embedding-eval-infrastructure` into `feat/pinecone-vector-storage` → `42e7945`; one conflict, `docs/DEVELOPMENT_STATUS.md` (kept both sections and decisions D87–D106 in order); `pyproject.toml` and `uv.lock` merged cleanly and the merged lock was byte-identical to a regenerated one; the two untracked evaluation files were backed up (identical `evaluation.md`; older plan draft) under the ignored `artifacts/backups/` |
| Merge to `main` | `git merge --no-ff feat/pinecone-vector-storage` → `27e16dd` (parents `833f71c`, `42e7945`; tree identical to the feature tip) |
| Post-merge local (`main`, Windows, uv 0.11.4) | `uv lock --check` exit 0 (102 packages); `uv sync --locked` exit 0; `scripts.check` all 4 PASS, **1721 passed, 11 skipped, 14 deselected**, 1 warning; leakage, egress, gate and production-boundary tests passed (178 when run alone) |
| Secret scan | 211 tracked files: no real value of `OPENAI_API_KEY`, `PINECONE_API_KEY` or `NEO4J_PASSWORD`; only two test fakes match the patterns; `.env` and `artifacts/` are untracked |
| Push | `833f71c..27e16dd` to `origin/main` (10 commits, no force); remote `Manoj10041996/policypilot-project`; `main` = `origin/main` |
| GitHub Actions, `main` | Run [48380892502](https://github.com/Manoj10041996/policypilot-project/actions/runs/48380892502) for `27e16dd` (push): **success** in about 1 minute; job "Offline quality checks": set up job, checkout, set up uv, install Python, verify lockfile, install locked dependencies, run offline quality checks, post steps and complete job all success. The `pages-build-deployment` run 48380890630 also succeeded |
| Dependencies | `pinecone==10.3.0` (with `h2` 4.4.1, `hpack` 4.2.0, `hyperframe` 6.1.0, `msgspec` 0.22.0, `orjson` 3.13.0), `openai==3.59.0` (`jiter` 0.19.0), `tiktoken==0.14.0`, `numpy==2.5.5`, `lightrag-hku==1.5.8`; no unrelated upgrade |
| Not run | paid embedding evaluation or live Pinecone calls after the merge (nothing relevant changed); the private delete-LSN diagnostic; `pytest -m ocr`; AI evaluation of answers (no answer path exists) |
| Limitations | Section 3, Task 17 item 14 and the evaluation section: synthetic-vector smoke only (no real embeddings, bulk-load cost or rate limits verified); the 404 on deleting a missing namespace and the delete LSN header are not individually confirmed; lightrag loads the working directory's `.env` into `os.environ` on import; the held-out split is spent; indexing, retrieval, the Neo4j graph adapter, KV/status storage tests and the agent do not exist yet |

### Task 18 (local verification on `feat/graph-kv-integration`, before commit)

| Check | Result |
|:--|:--|
| `scripts.check` | All 4 PASS: `ruff format --check .` (213 files already formatted), `ruff check .` (all checks passed), `mypy app scripts` (strict, no issues in 92 source files), `pytest -m "not live and not ocr"`: **1806 passed, 11 skipped, 21 deselected**, 1 (pre-existing, unrelated) warning, 448.81 s |
| New offline tests, run directly | `test_lightrag_stores.py` 12, `test_lineage_links.py` 24, `test_regulation_links.py` 18, `test_lineage_store.py` 10, `test_lightrag_lifecycle.py` 9 — all pass individually and as part of the full suite above |
| Corpus-dependent (needs the reference corpus; skipped in CI) | `tests/integration/test_lineage_corpus.py`: **3 passed in 63.72 s** (builds its own catalog in a temp directory; never writes to `p1-policypilot/`) |
| Live Neo4j (needs `docker compose up -d neo4j` and `NEO4J_PASSWORD` in `.env`; not run in `scripts.check`, not run in CI) | `tests/integration/test_neo4j_graph_live.py -m live`: **7 passed**, re-run clean after the D116 cleanup-robustness fix (database guard and its reproduction without the guard, workspace isolation with colliding keys, drop-workspace isolation, native Neo4j restart/deletion/provenance, PP*-exclusion with a deliberate key collision); cleanup additionally proven under a deliberately injected failure (D116), then the injection reverted and the suite re-confirmed green |
| Cleanup verification after the live run | Independently queried (not asserted by the tests alone): `MATCH (n) RETURN count(n)` → 0; `SHOW INDEXES` → only Neo4j's two permanent system `LOOKUP` indexes; `SHOW DATABASES` → `neo4j`, `system` only (the deliberately wrong database name from the guard test was never created); container `policypilot-neo4j:5.26.34` unchanged and healthy throughout |
| Not run | commit, merge, push; any paid call; any Pinecone call; real-corpus indexing into LightRAG; the private delete-LSN diagnostic; Task 19 |
| Limitations | `app/knowledge_graph/lineage_store.py` has no offline behavioral test (query construction only; behavior rests on the live run); `RETIRED_BY`/`CHANGES_RULE` edges need release events (deferred); Pinecone, retrieval and the agent remain out of scope here |

### Task 18 post-merge verification

| Check | Result |
|:--|:--|
| Commit amendment | `8759e47` amended to `8663a13` to correct a test-count typo in the commit message ("85" → "83 collected tests"); tree hash `d53d44f7e37ebac77ce36ed7edab4b805c907dec` identical before and after (verified by `git rev-parse HEAD^{tree}`), so only the message changed |
| Merge to `main` | `git merge --no-ff feat/graph-kv-integration` → `c21db11` (parents `e0f76b1`, `8663a13`; `main`'s tree now equals the feature branch tip's tree exactly — no conflicts, `main` had not moved) |
| Post-merge local (`main`, Windows, pinned uv 0.11.4) | `uv lock --check` exit 0 (102 packages, no changes needed); `uv sync --locked` exit 0 (checked 101 packages); `uv run --locked python -m scripts.check` all 4 PASS, **1806 passed, 11 skipped, 21 deselected**, 410.43 s |
| Decisions preserved | Programmatically verified: **D1–D116 all present exactly once**, none missing, none duplicated |
| `CLAUDE.md` | `git diff --stat e0f76b1 main -- CLAUDE.md` empty — unchanged throughout |
| Secret scan | `git diff e0f76b1 main`: only `.get_secret_value()` pass-throughs and one clearly-labeled `FAKE-...` test password; no real credential value |
| Push | `e0f76b1..c21db11` to `origin/main` (2 commits: `8663a13`, `c21db11`; no force); remote confirmed as `Manoj10041996/policypilot-project` (never the upstream reference repo) before pushing; `origin/main` fetched first and confirmed still at `e0f76b1` (no unexpected remote change); `main` = `origin/main` = `c21db11` after push |
| GitHub Actions, `main` | Run [48480380986](https://github.com/Manoj10041996/policypilot-project/actions/runs/48480380986) for `c21db11` (push): **success**, 1 m 8 s; job "Offline quality checks": set up job, checkout, set up uv, install Python, verify lockfile, install locked dependencies, run offline quality checks, post steps and complete job all success. The `pages-build-deployment` run 48480379491 also succeeded |
| Live Neo4j | Not re-run post-merge (no relevant implementation change since the last live pass, which already included the D116 cleanup-robustness fix and its injected-failure proof) |
| Branches and worktree kept | `feat/graph-kv-integration` (local only), `feat/pinecone-vector-storage`, `feat/embedding-eval-infrastructure` and its worktree `C:\policypilot-embedding-eval` — all preserved, none deleted |
| Not run | paid calls, Pinecone access, real-corpus indexing, the private delete-LSN diagnostic, Task 19 |

### Task 19 (local verification before commit, on `main`)

| Check | Result |
|:--|:--|
| `scripts.check` (final code, after the resume fix) | All 4 PASS: `ruff format --check .` (227 files already formatted), `ruff check .`, `mypy app scripts` (strict, 98 source files), `pytest -m "not live and not ocr"`: **1913 passed, 11 skipped, 22 deselected**, 1 (pre-existing, unrelated) warning, 615.03 s |
| Focused suites after the last change | `test_sample_indexing`, `test_ingest_cli`, `test_openai_wrapper_lightrag_integration`: 39 passed |
| Real execution | Workspace `task19samplev2`: `v1` 12 chunks and `v2` 14 chunks `processed`; every chat call `stop`, 0 reasoning tokens; 26 chunk vectors, 275 entities, 395 relationships equal across Pinecone, Neo4j and KV; entity and relationship provenance classified and consistent (item 8) |
| Retrieval | 2 fresh-embedding queries, expected chunk in the top 5 for each version (item 9). The first attempt's marker matched several chunks and reported the wrong rank; it was rerun with the expected chunk fixed by position. Both runs are in the ledger ($0.00000481 each) |
| Idempotency | Identical command re-run on the completed documents: manifest byte-identical, no extraction or embedding call; only the availability probe was billed |
| Cumulative cost | $0.79547939 of $1.00 (actual billed $0.71577339 + $0.0797 unsettled reservations) |
| Not run (at that time) | commit, merge, push; the live test `test_task19_workspace_live.py` after the cache-identity change (it was updated for the new required argument and has still not been re-run); any CI run for this work (see the next section); full-corpus indexing; Task 20 |
| Verification scripts | `artifacts/task19/{verify_v2,verify_relationships,retrieval_check,migrate_cache}.py` (ignored; kept as diagnostic artifacts) |

### Task 19 post-merge verification and CI correction (2026-12-11)

`feat/sample-indexing` was merged with `--no-ff` as `d93c45e` (parents `e06793a` and `1d51ecf`; tree
`8c9ddbfe` equal to the branch tree). Post-merge on `main`: `uv lock --check` exit 0 (102 packages),
`uv sync --locked` exit 0, `scripts.check` all 4 PASS with **1913 passed, 11 skipped, 22 deselected**
(427.66 s); whitespace, secret and forbidden-path checks clean; `CLAUDE.md` unchanged; D1–D124 each
present once; `origin/main` unchanged at `e06793a` before the push. `main` was pushed without force
(`e06793a..d93c45e`). **CI then failed twice on pushed commits; both failures were hidden by the
developer machine, not by product code.**

| Step | Result |
|:--|:--|
| CI run 48748804917 on `d93c45e` | **Failure.** Format, lint and types PASS; tests 4 failed, 1857 passed, 63 skipped. The four `build_sample_lightrag` tests in `tests/unit/test_lightrag_app.py` raised `ValueError: Storage implementation 'PineconeVectorDBStorage' requires … PINECONE_API_KEY` |
| Root cause 1 | `lightrag.lightrag` calls `load_dotenv(".env")` on import (confirmed: `PINECONE_API_KEY` is absent after `import lightrag` and present after `import lightrag.lightrag`), so the developer's `.env` supplied `PINECONE_API_KEY` and `NEO4J_*` to LightRAG's fail-fast storage check locally. CI has no `.env`. The credential-free reproduction also showed that `NEO4J_URI`, `NEO4J_USERNAME` and `NEO4J_PASSWORD` were required next |
| Fix 1 (`d72fae5`, merge `9cde090`, test-only) | An autouse fixture sets dummy `PINECONE_API_KEY` and `NEO4J_*` values with `monkeypatch` (non-resolvable host) and replaces `PineconeVectorDBStorage.client_opener` with a function that fails the test if called; a new test proves construction still refuses to start without `PINECONE_API_KEY`; a new test proves the offline network guard is active. Production code unchanged. Credential-free clean worktree: 1853 passed, 73 skipped |
| CI run 48751519298 on `9cde090` | **Failure.** The same four tests, now `RuntimeError: network access is blocked in offline tests` (the offline guard worked). Root cause 2: `build_sample_lightrag` passes no tokenizer, so `LightRAG.__post_init__` builds its default `TiktokenTokenizer`, which downloads the `o200k_base` vocabulary on a cold cache (`lightrag.py:2115` → `tiktoken` → `requests`). The developer machine's populated tiktoken cache (`%TEMP%\data-gym-cache`) hid it; the first clean-room runs shared that cache |
| Reproduction before fix 2 | Fresh process, no credentials, no `.env`, empty `TIKTOKEN_CACHE_DIR` and `DATA_GYM_CACHE_DIR`: the four tests failed at the network guard |
| Fix 2 (`be1dc43`, merge `df364d8`, test-only) | The same fixture replaces only `lightrag.lightrag.TiktokenTokenizer` with the offline `StubTokenizer` already used by the other LightRAG tests. The network guard stays active, no vocabulary is downloaded (the cold cache directories stayed empty), production code and credential validation are unchanged (diff: one test file) |
| Verification of fix 2 | Cold caches, no credentials: all 7 tests in `test_lightrag_app.py` pass, each also passes alone in its own process; complete offline suite on Windows 1853 passed, 73 skipped, all 4 checks PASS. Linux container (`ghcr.io/astral-sh/uv:0.11.4-python3.13-trixie`, Debian 13, Python 3.13, locked sync, no credentials, no `.env`, no corpus, git repository present, cold tokenizer caches): `scripts.check` all 4 PASS, **1863 passed, 63 skipped, 22 deselected**. Local with the real `.env` and warm caches: the affected file and its neighbours 75 passed |
| Skip counts | The credential-free Windows 73 and CI's 63 reconcile: both skip the same 62 reference-corpus tests (33 + 16 + 9 + 4; the clone is absent) and 1 tokenizer-vocabulary test; Windows adds 9 asyncio-loopback skips and 1 symlink skip. The local 11 are those 10 Windows-only skips plus the tokenizer test (the corpus is present locally). The Linux container reproduced CI's 63 exactly. No other test depended on local state |
| Push and CI | `origin/main` unchanged before each push; pushes without force (`d93c45e..9cde090`, `9cde090..df364d8`). **CI run 48753214305 on `df364d8`: success** |
| Not run | Docker image `ubuntu:24.04` itself (the uv Debian image was used; same Linux, Python 3.13 and uv 0.11.4); any paid call; the live test `test_task19_workspace_live.py`; Task 20 |

Task 19 is completed. No decision numbers were added or changed; D1–D124 are unchanged. The
documentation commit that records this is itself not recorded here, so no further documentation
commit is needed to cite its own CI result.

### Task 21 (local verification before commit, on `feat/evidence-retrieval`)

| Check | Result |
|:--|:--|
| Red/green | Each slice's tests were written first and failed on the missing module (`ModuleNotFoundError`); the review corrections were written first and failed (signature and behaviour errors) before the code was changed |
| Retrieval suites | `test_retrieval_vector` 30, `test_retrieval_graph` 19, `test_retrieval_eligibility` 28, `test_retrieval_conflicts` 28, regression `test_retrieval_temporal_leakage` 12: 117 in all, all passing |
| Per-commit checks | Each commit extracted with `git archive` into a scratch directory (`app` imported from the extraction): format, lint and strict `mypy app scripts` pass at all four, with 30, 49, 89 and 117 tests passing (before committing, a first stage-1 snapshot failed the format check on a hand-trimmed `models.py`; it was formatted and rechecked, and the committed version passes) |
| Local full gate (corpus present) | `uv run python -m scripts.check` all 4 PASS on the final code (after the review corrections and the override scope rule): **2082 passed, 11 skipped, 22 deselected**, 632 s. A gate on the committed branch tip passed the same way (**2082 passed, 11 skipped, 22 deselected**, 502 s) |
| Not run | Any live, paid or Docker test; a credential-free cold-cache clean-room run; a Linux run; CI; the section 10 focused evaluations (the commands do not exist); merge, push |

### Task 21 post-merge verification and CI (2026-12-11)

`feat/evidence-retrieval` (`99645ef`, tree `a055ddff`) was merged with `--no-ff` into `main` as
`5753cca` (parents `c45ee63` and `99645ef`; tree equal to the branch tree). The branch is kept.

| Step | Result |
|:--|:--|
| Baseline before the merge | Branch clean; after a fetch `main` equalled `origin/main` at `c45ee63` (0 ahead, 0 behind); the branch forked directly from it. The first `git merge` attempt failed on a command-line mistake (`-F -` is not supported by `git merge`) before changing anything; it was repeated with `-m` |
| Clean room, credential-free and cold-cache | A local clone of `main` (so `.git` is present) with no `.env`, corpus, artifacts or credentials, credential-like variables removed from the process, its own locked environment (`uv lock --check`: 102 packages; `uv sync --locked --offline`), empty `TIKTOKEN_CACHE_DIR` and `DATA_GYM_CACHE_DIR`: `scripts.check` all 4 PASS, **2019 passed, 74 skipped, 22 deselected**, 111 s; both caches stayed empty. A first attempt used `git archive` (no `.git`) and failed exactly one test, `test_git_state_is_collected_from_a_repository_or_reported_as_unknown`, which needs a repository; this is an artefact of that method (the test predates Task 21 and is unrelated), not a product failure, and no test was changed |
| Static checks on the merge diff | 12 files, +2565/−2; `git fsck --full` reported only dangling objects; `git diff --check` clean; no forbidden path, secret pattern or CRLF; `CLAUDE.md`, `pyproject.toml`, `uv.lock` unchanged |
| Push | `origin/main` re-fetched unchanged at `c45ee63`; `git push origin main` without force: `c45ee63..5753cca` |
| CI run 48791950197 on `5753cca` | **Success.** Offline quality checks job: format, lint, types and tests PASS; **2029 passed, 64 skipped, 22 deselected**, 45 s of tests on Linux. It reconciles with the clean room: 2019 + 74 = 2029 + 64 = 2093 tests, the 10 Windows-only skips run on Linux. `pages-build-deployment` run 48791947337 also succeeded |
| Not run | Any paid call, live or Docker test; the section 10 focused evaluations (commands do not exist); Task 22 |

**Task 21 is completed.** Retrieval stays offline: lifecycle decisions are injected, the real corpus has
none yet (item 58), and every limitation in items 58–67 still applies. The documentation commit that
records this is itself not recorded here, so no further documentation commit is needed to cite its own
CI result.

### Task 20 (local verification before commit, on `feat/initial-ingestion-orchestration`)

| Check | Result |
|:--|:--|
| Focused suites | `test_sample_indexing`, `test_ingest_cli`, `test_build_catalog`: 97 passed; the real-corpus readiness integration test (`test_catalog_corpus.py -k readiness`): 1 passed in 111 s |
| Red/green | Each new test group was run before its code and failed on the missing feature (import errors, 13 failing CLI tests); a deliberate mutation (provisional treated as confirmed) was caught by `test_classify_version_…` and reverted |
| Credential-free, cold-cache clean room | A copy of the working tree without `.env`, credentials, corpus or artifacts, its own locked environment (`uv sync --locked --offline`), empty `TIKTOKEN_CACHE_DIR` and `DATA_GYM_CACHE_DIR`: `scripts.check` all 4 PASS, **1902 passed, 74 skipped, 22 deselected**, 67 s; both cache directories were still empty afterwards. A first attempt that reused the original `.venv` failed only `test_app_imports_outside_project_root` (the editable install pointed at the original root; a method artefact, not a product failure) |
| Local full run (corpus present, real `.env`) | `scripts.check` all 4 PASS: `ruff format --check`, `ruff check`, `mypy app scripts` (strict), `pytest -m "not live and not ocr"`: **1965 passed, 11 skipped, 22 deselected**, 576 s |
| Not run (at that time) | Linux container run (Docker image `ghcr.io/astral-sh/uv:0.11.4-python3.13-trixie`); any live, paid or Docker test; CI; merge, push (all but the first two are recorded in the next section) |

### Task 20 post-merge verification and CI (2026-12-11)

`feat/initial-ingestion-orchestration` (`ca558c0`, tree `054efd13`) was merged with `--no-ff` into
`main` as `ee080da` (parents `0d7158f` and `ca558c0`; tree equal to the branch tree). The branch is kept.

| Step | Result |
|:--|:--|
| Baseline before the merge | `main` at `0d7158f`, clean, equal to `origin/main` after a fetch (0 ahead, 0 behind); the branch forked directly from it |
| Lock and sync | `uv lock --check` exit 0 (102 packages resolved); `uv sync --locked` exit 0 (101 packages checked); working tree clean afterwards |
| Static checks on the merge diff | `git diff --check` clean; no secret patterns; no forbidden path (`p1-policypilot/`, `artifacts/`, `.env`, `.claude/`, `.venv/`); all files LF; D1–D128 each present exactly once; `CLAUDE.md` unchanged |
| Post-merge offline checks, credential-free and cold-cache | A copy of `main` without `.env`, credentials, corpus or artifacts, its own locked environment (`uv sync --locked --offline`), empty `TIKTOKEN_CACHE_DIR` and `DATA_GYM_CACHE_DIR`: `scripts.check` all 4 PASS, **1902 passed, 74 skipped, 22 deselected**, 70.5 s; both caches stayed empty. The full corpus parser validation was not repeated (no parser, corpus or catalog input changed since the Task 20 `--validate` run) |
| Push | `origin/main` re-fetched unchanged at `0d7158f`; `git push origin main` without force: `0d7158f..ee080da` |
| CI run 48760977352 on `ee080da` | **Success.** Offline quality checks job: format, lint, types and tests PASS; **1912 passed, 64 skipped, 22 deselected**, 41 s on Linux. It reconciles with the clean room: the 10 Windows-only skips run on Linux (74 − 10 = 64), and the one extra skip against Task 19's 63 is the real-corpus readiness test, which needs the reference clone CI cannot see. `pages-build-deployment` run 48760975748 also succeeded |
| Preserved | Every branch, the Task 19 manifests (`manifest.json`, `manifest_v2.json`), the usage ledger, both LightRAG workspaces (`task19sample`, `task19samplev2`) and the diagnostic artifacts were only read; the generated readiness and dry-run reports stay under the ignored `artifacts/ingest/` |
| Not run | Any paid call, availability probe or live indexing; the Linux container run of the Task 20 tests beyond CI's own run; Task 21 |

**Task 20 offline orchestration is completed.** Full-corpus execution stays disabled: `--all --execute`
is refused by `NORMALIZATION_READY = False` (D128) until Task 11 is done, compatibility is verified
and a separate budget approval above the $1.00 cap is given. The documentation commit that records
this is itself not recorded here, so no further documentation commit is needed to cite its own CI
result.

### Phase 5 (local verification before commit, on `feat/deterministic-tools`, 2026-12-11 to 2026-12-12)

| Check | Result |
|:--|:--|
| Red/green | Tests were written before their code and failed on the missing module or name; the join-bypass and review tests failed before their fixes |
| Per-commit snapshots | Trees `6ecffc67`, `3d6d8851`, `8d94a4d9`, each exported with its own locked environment and no corpus: format, lint and types pass; **2113 / 2243 / 2307 passed, 1 failed, 78 / 78 / 83 skipped**. The failure each time was the existing git-state test (the exports had no `.git`); rerun in a real clone of each snapshot it passed. Real-data tests: 4, 4 and 9 passed |
| Commit trees | The three commits' trees equal the tested snapshot trees |
| Local full gate (corpus present) | `scripts.check` all 4 PASS on the final code: **2380 passed, 11 skipped, 23 deselected**, 600 s |
| Interrupted runs | A background gate was stopped by the system for low memory during the review verification; it was rerun one job at a time |
| Not run | Any live or paid call (including the eCFR smoke test), Docker tests, the section 10 focused evaluations (commands do not exist), a full gate with the corpus on snapshots 1 and 2; Linux and CI (run afterwards, see below) |

### Phase 5 post-merge verification (2026-12-12)

`feat/deterministic-tools` (`403609d`, tree `8d94a4d9`) was merged with `--no-ff` into `main` as
`d11d308` (parents `2911ef7` and `403609d`; tree equal to the branch tree). The branch is kept.

| Step | Result |
|:--|:--|
| Baseline before the merge | Branch clean; after a fetch `main` equalled `origin/main` at `2911ef7` (0 ahead, 0 behind). The first merge attempt failed on `-F -` before changing anything and was repeated with a message file |
| Lock | `uv lock --check --offline` (uv 0.11.4): 102 packages, exit 0 |
| Static checks on the merge diff | 28 files, +6199/−0; `git diff --check` clean; no forbidden path, key pattern or CR in committed files; `CLAUDE.md`, `pyproject.toml`, `uv.lock` unchanged |
| Full gate on merged `main` (corpus present) | `scripts.check` all 4 PASS: **2380 passed, 11 skipped, 23 deselected**, 420 s |
| Clean room, credential-free and cold-cache | A local clone of `main` with no `.env` or corpus, credential variables removed, its own locked environment, empty `TIKTOKEN_CACHE_DIR` and `DATA_GYM_CACHE_DIR`: all 4 PASS, **2308 passed, 83 skipped, 23 deselected**, 135 s; both caches stayed empty. It reconciles with the full gate (2308 + 83 = 2380 + 11 = 2391) |
| Not run (at that time) | Push, CI, any live, paid or Docker test, Linux (push, CI and Linux are recorded below) |

### Phase 5 push and CI (2026-12-12)

| Step | Result |
|:--|:--|
| Push | After a fetch `origin/main` was unchanged at `2911ef7` and local `main` was 5 ahead, 0 behind; `git push origin main` without force: `2911ef7..5ad3de2` (the three feature commits, the merge `d11d308` and the documentation commit `5ad3de2`). The feature branch was not pushed |
| CI run 48946031232 on `5ad3de2` | **Success.** Offline quality checks job: format, lint, types and tests PASS; **2318 passed, 73 skipped, 23 deselected**, 49 s of tests on Linux. It reconciles with the clean room: 2308 + 83 = 2318 + 73 = 2391 tests, the 10 Windows-only skips run on Linux. `pages-build-deployment` run 48946029944 also succeeded |
| Pending | The live eCFR smoke test (needs approval) and the section 10 focused evaluations (`scripts.run_evaluation` does not exist) |

**Phase 5 is completed.** The tools are offline and uncalled: no agent or CLI uses them yet, no live
regulation request has been made, and the limitations in items 68–74 still apply. The documentation
commit that records this is itself not recorded here, so no further documentation commit is needed to
cite its own CI result.

### Baseline lifecycle pilot (local and post-merge verification, 2026-12-12)

| Step | Result |
|:--|:--|
| Red/green | The unit tests were written first and failed on the missing module; the one later failure was in a test helper that omitted the section path real parsed documents carry |
| Branch gate before commit | `scripts.check` all 4 PASS with the corpus: **2445 passed, 11 skipped, 23 deselected** |
| Catalog | `artifacts/catalog/catalog.sqlite` had the same SHA-256 before and after derivation and the gates |
| Baseline before the merge | After a fetch `main` equalled `origin/main` at `b1e1ebb`; merge `47c4490` (parents `b1e1ebb` and `07db1d2`; tree equal to the branch tree). The branch is kept |
| Static checks on the merge diff | 3 files, +1024/−0; `git diff --check` clean; no forbidden path or key pattern; LF; `CLAUDE.md`, `pyproject.toml`, `uv.lock` unchanged; `uv lock --check` exit 0 |
| Full gate on merged `main` (corpus present) | All 4 PASS: **2445 passed, 11 skipped, 23 deselected**, 542 s |
| Clean room (no `.env`, corpus or credential variables; own locked environment) | All 4 PASS: **2359 passed, 97 skipped, 23 deselected**, 94 s; tiktoken caches stayed empty. 2359 + 97 = 2445 + 11 |
| Not run | Any live, paid or Docker test; the section 10 focused evaluations. The push and CI result of the commit recording this are not recorded here (user decision: no follow-up commit) |

### Phase 6 (local verification before commit, on `feat/agent-answers`, 2026-12-12)

| Step | Result |
|:--|:--|
| Red/green | New tests were written first; the obligation regression tests were also shown to fail with the check removed |
| First full gate | Format, lint and types passed; pytest was **stopped about 19% through** by Claude Code because system memory was critically low (not a test failure) |
| Full gate, second run (supplied data present) | All 4 PASS: **2547 passed, 11 skipped, 23 deselected**, 626 s; one known FastAPI `DeprecationWarning` |
| Skipped | 9 API tests (Windows; they run on Linux CI), 1 tokenizer vocabulary not downloaded, 1 symbolic link not permitted |
| Offline `ask` on supplied data | Case, deadline, explicit `--as-of`, unknown case, not-covered and action-request questions answered or refused; regulation and document questions stop at `--allow-paid` |
| Not run | 23 live and `ocr` tests; any paid or live call; Linux CI; a clean-room run without `.env` and corpus; focused evaluations |

### Phase 6 post-merge verification (2026-12-12)

| Step | Result |
|:--|:--|
| Each commit on its own | Format, lint, types and the new tests passed in a temporary worktree without `.env` or supplied data (46, 70, 81, 117 and 126 tests, cumulative) |
| Commit order | Validate and generate precede orchestrate, unlike the task description, so that every commit imports |
| Before the merge | After a fetch `main` was clean and equal to `origin/main` at `d0a60db` |
| Merge | `aa4ed5b` (parents `d0a60db` and `eb425f9`; tree equal to the branch tree). The branch is kept and not pushed |
| Full gate on merged `main` (supplied data present) | All 4 PASS: **2547 passed, 11 skipped, 23 deselected**, 1772 s (626 s before the merge; the cause of the difference was not investigated); one known FastAPI `DeprecationWarning` |
| Not run | 23 live and `ocr` tests; any paid or live call; focused evaluations. The push and CI result of the commit recording this are not recorded here |

### Phase 6 fix — passage limit (branch `fix/passage-cap`, 2026-12-12; `--no-ff` merge `2a4e95d`; pushed, CI run 48980578679 success)

Found while preparing the smoke-test plan: the model was offered at most 120 passages, silently. Six
`CPS-SOP-211` chunks hold up to 138 (v1) or 150 (v2), so the v1 posting-target sentence could be cut
off before the model saw it. There was also no limit by size.

Now one bound (`bound_spans`) applies to both routes: at most 200 passages and 24,000 characters,
whole passages only. The answer or refusal says how many were left out, and the conflict check reads
every eligible passage, offered or not. No six-chunk result of either version is truncated.

| Step | Result |
|:--|:--|
| Red | 7 new tests failed first, including one on the real v1 text (skips where the catalog is not built) |
| Green | Format, lint and mypy passed; 189 focused tests passed (agent, generation, regression and boundary tests), then 28 (two more source scans and the cap tests again) |
| Full gate in one run | **Not completed:** one run was stopped by Claude Code (system memory critically low), a second was stopped about 19% through pytest to switch to batches. Its format, lint and mypy steps had passed on this code |
| Offline suite in batches | 10 non-overlapping batches covering all 129 test files: **2554 passed, 0 failed, 11 skipped, 23 deselected** (2565 selected of 2588 collected, matching the gate); one known FastAPI `DeprecationWarning` |
| Skipped | 9 API tests (Windows; they run on Linux CI), 1 tokenizer vocabulary not downloaded, 1 symbolic link not permitted |
| Not run | 23 live and `ocr` tests; Linux CI; any paid or live call |

### Phase 6 live smoke tests (from `2a4e95d`, 2026-12-12, user-approved)

Questions written for this test (not from the public set). Each run once, no retries; live
regulation APIs and tracing off.

| | Regulation (`--as-of 2025-06-01`) | Document (`--as-of 2024-06-01`) |
|:--|:--|:--|
| Question | How many business days can a bank give a consumer to send written confirmation of an oral notice under 12 CFR 1005.11? | How many business days after the notice of error does Harborline's internal target give to decide and post provisional credit? |
| Result | **Passed**: paragraph (b)(2) only, version effective 2019-04-01 (sha256 `bcd4a256e729`) | **Passed**: one citation, `CPS-SOP-211` **v1** (7th business day); v2 absent |
| OpenAI calls (tokens in/out) | probe 13/4; selection 2523/11 | embedding 23; probe 13/4; selection 4639/11 |
| Recorded cost (cap) | $0.002611 ($0.04) | $0.004730 ($0.07) |

Both quotes were checked verbatim against their stored sources. Total recorded cost $0.007341; each
probe also sends one request OpenAI rejects, which the ledger does not record. The document run
opened three Pinecone namespaces; query counts and read units are not recorded by the code, no write
was logged and the local index files were unchanged. Two single questions show the live path works;
they say nothing about accuracy.

**Found by the document run:** neither entry point used the Task 18 Neo4j guard. With
`NEO4J_DATABASE` unset, LightRAG guessed `chunk-entity-relation`, attempted `CREATE DATABASE` (refused
by Community Edition) and fell back to the default database. The answer did not depend on the graph.

### Neo4j guard fix (branch `fix/neo4j-guard`, 2026-12-12)

`scripts.ask` (document questions) and `scripts.ingest --execute` now export the configured database
(default `neo4j`) and start LightRAG only through `initialize_storages`, which checks the database
first and the bound database afterwards. Ingest also checks before its first paid call. A missing or
unreachable database exits 2. Regression tests run both entry points against LightRAG's real Neo4j
startup code and a fake server. Not run against a real server or with any paid call.

| Step | Result |
|:--|:--|
| Red | 7 new tests failed first; a control test reproduced the guessed name, the create attempt and the fallback |
| Format, lint, mypy | Passed |
| Offline suite in 10 non-overlapping batches (130 test files) | **2562 passed, 0 failed, 11 skipped, 23 deselected**; one known FastAPI `DeprecationWarning` |
| Not run | A single `scripts.check` run; live and `ocr` tests; a real Neo4j server; Linux CI; any paid call |

### Phase 7 — change releases (local verification, on `feat/change-releases`)

| Check | Result on the final code |
|:--|:--|
| `ruff format --check .`, `ruff check .`, `mypy app scripts` (strict) | pass (305 files; 139 typed) |
| `pytest -m "not live and not ocr"`, run as 10 non-overlapping batches (130 files, 2692 tests) | **2681 passed, 0 failed, 11 skipped**, 23 deselected (21 live, 2 OCR). Batches 1–2 (integration, 96 tests) were rerun on the final code |
| Three real releases on the real baseline (batch 3) | 13 passed |
| Single-command `scripts.check` | **not completed**: stopped twice by the harness for low system memory |
| Skips | 9 API tests (Windows socket guard), 1 tokenizer vocabulary absent, 1 symlink not permitted |
| Scratch replay with offline indexes | 329 → 331 → 333 → 334 versions; no earlier chunk changed; replay `unchanged`; official catalog, Task 19 manifest and `artifacts/lightrag` hashes unchanged |
| Scratch-only made-up DELETE of the memo | its 5 chunks and their 5 cache entries purged; `release_3` untouched |
| Not run (at that time) | live and `ocr` tests, Linux CI, focused evaluations (no runner), any paid call |

Each commit was validated on its own tree with format, lint, strict types and the whole offline
selection (in groups):

| Commit | Selected tests |
|:--|:--|
| `35bbce0` `feat: apply incremental upserts` | 2619: 2608 passed, 11 skipped |
| `a167795` `feat: handle retirement and deletion` (includes the three-release replay) | 2653: 2642 passed, 11 skipped |
| `feat: complete recoverable release processing` | 2692: 2681 passed, 11 skipped (code byte-identical to the final tree above) |

**Defects found before commit and fixed test-first:** (a) a removal kept all of a version's
extraction-cache entries when any one chunk was shared, leaving deleted text cached; the cache is
now purged chunk by chunk. (b) The offline index started LightRAG stores outside the guard module
(D163); it now starts through `initialize_offline_storages`, which refuses a database graph store.
(c) A version delivered again after a DELETE was not re-indexed, and a repeat delivery could add a
supersession or revive a deleted version.

### Phase 7 post-merge verification, push and CI (2026-12-12)

| Check | Result |
|:--|:--|
| Merge `076d547` (parents `6edc69d`, `12bdca7`) | contains all three feature commits; tree identical to the branch tip |
| On `main`: format, lint, strict types | pass |
| On `main`: unit and regression tests | 2581 passed, 2 skipped, 0 failed; integration tests not repeated (identical code) |
| Release tests with empty tokenizer caches | 104 passed; nothing downloaded |
| Official catalog, Task 19 manifest, `artifacts/lightrag` | hashes unchanged |
| Push | normal push `6edc69d..076d547` |
| CI run [49072743788](https://github.com/Manoj10041996/policypilot-project/actions/runs/49072743788) on `076d547` (Ubuntu) | **success**, first attempt: 2591 passed, 101 skipped, 23 deselected; format, lint, types pass |
| pages-build-deployment run 49072742449 | success |

The CI skips include every test that needs the reference corpus, so the three-release replay on real
data is verified locally only.

### Phase 8, slice 1 — post-merge verification, push and CI (2026-12-13)

| Check | Result |
|:--|:--|
| Pre-commit review | no local credential value or key pattern, and no public question, answer, quote or question ID, in the added lines; no artifact, env or data file staged; reference clone clean at `799585d` |
| Merge `4d71115` (parents `b12068e`, `2aa3cf9`) | tree identical to the branch tip |
| On `main`: format, lint, strict types | pass |
| On `main`: evaluation, regression, boundary, agent, ask and generation tests | 643 passed, 1 skipped; the full suite was not repeated (identical tree) |
| Push | normal push `b12068e..4d71115` |
| CI run [49078945703](https://github.com/Manoj10041996/policypilot-project/actions/runs/49078945703) on `4d71115` (Ubuntu) | **success**, first attempt: 2670 passed, 101 skipped, 23 deselected; format, lint, types pass |
| pages-build-deployment run 49078944565 | success |

This verifies the evaluation code, not the system's answers. CI has no reference corpus and makes no
paid call.

## 6. Pending work

| Item | When |
|:--|:--|
| CI access to reference data: clone upstream at `799585d` with `-c core.autocrlf=false`, or keep data-dependent tests out of default CI | Foundation |
| User review of the 29 OCR reference transcriptions (`artifacts/ocr_reference/pages/`); only reviewed references can make OCR spans `source_verified` | User |
| Identity collisions DOP-210@v2 and DOP-211@v2 (edited legacy copies) and the unresolved records (20 emails without a version, XLS-ESC v4 ID conflict, Approval Authority Matrix with two registry rows) need a user or authority decision, or release semantics | User / later tasks |
| Baseline lifecycle derivation: **done** for the corpus (D180–D185); 27 versions stay unresolved and 2 blocked, listed by `scripts.lifecycle_report` | Closed |
| Lifecycle integration: persisted eligibility in SQLite (schema migration), and reading a release state from the retrieval filter, `scripts.ask`, the API and evaluation (release events already become facts, Phase 7) | Releases / retrieval — needs a plan and approval |
| Change-release follow-ups: a production index of release content (paid; needs a budget, and merged entity summaries must not keep deleted text); `submission/changes_applied.md`; the `DOP-210@v2` collision and unresolved identities. `DOP-211@v2` stays blocked by decision (D167) | Releases — needs a plan and approval |
| Authority resolution: the rule table (`[rule_from, rule_to)`, scope, correction history), precedence by authority, scope, effective dates and explicit overrides (never recency alone), and conflict detection; replaces the provisional prefix tiers (D68) | Conflict / answers — needs a plan and approval |
| Task 12 — scope unresolved until the original roadmap is reconciled with these task numbers (user decision 2026-12-09). Do not repeat Task 10 (metadata extraction and registry reconciliation, done); an untracked `plan-review/` note maps roadmap prompt 12 to that work | Awaiting roadmap reconciliation |
| `.claude/settings.json`, `.claude/hooks/check_command.py`, `.claude/rules/frontend.md` (`ingestion.md` supplied 2026-12-07; `evaluation.md` committed with `27e16dd`) | When supplied by the user |
| Private Pinecone delete-LSN diagnostic (`tests/integration/test_pinecone_delete_lsn_diagnostic.py`): deferred and unapproved; its gate `POLICYPILOT_PINECONE_DELETE_LSN_DIAGNOSTIC` must be renamed (the strict settings loader rejects unknown `POLICYPILOT_*` names) before it can run | Only if the delete-LSN design question is reopened |
| `RETIRED_BY`/`CHANGES_RULE` lineage edges, and `supersedes` edges for released versions, in Neo4j (the release events now exist) | Releases — needs a plan and approval |
| **Task 20 follow-ups:** full-corpus wiring is **done** (D186–D189) but never run live: paid pilot, then full run with a separate budget; a Linux-container run of the Task 20 tests | Paid runs need approval |
| **Task 21 follow-ups:** wiring retrieval to real lifecycle facts (baseline derivation, then releases); claim and override extraction from candidate chunks (agent task); a rule table for rule-level effective dates (item 43); a live retrieval check against the Task 19 sample workspace (two query embeddings, needs approval); a validated extraction step that produces trusted claims and overrides (D139); temporal retrieval evaluation probes for graph paths supported only by ineligible versions (item 60) | Retrieval/agent — needs a plan and approval |
| Bulk real-corpus indexing into LightRAG with the production stores (Neo4j graph, Pinecone vectors); the future ingestion implementation must use `ainsert_custom_chunks` for document-version identities (D111) and keep `delete_llm_cache=False` unless no surviving version shares the deleted version's exact text (D112) | Indexing — needs a plan and approval; depends on Task 11. A two-version sample exists (Task 19); a changed generation configuration needs a fresh workspace (D122) |
| **Phase 8 remaining:** a paid full-corpus indexing run and retrieval over it; calculator routing for deadline questions without a case number; release-aware retrieval and an index of release content; then paid evaluation of `baseline` and `release_1..3`, failure analysis, the `/ask` endpoint, the backend Dockerfile and `submission/` | Each needs a plan and approval; paid runs need a budget |
| **Phase 6 follow-ups:** focused evaluations (the runner exists, Phase 8; paid runs not done); aggregate queries; bank targets beside legal limits; the `CLAUDE.md` section 9 starter-state text | Agent, on approval |
| **Phase 5 follow-ups:** typed aggregate queries for database questions; **pending:** the live eCFR smoke test and the section 10 focused evaluations; verification of an operating calendar; the `CLAUDE.md` section 9 starter-state text, which still says no tools exist | Agent, or on approval |
| **Baseline lifecycle pilot follow-ups:** the other two-version families, then families with three or more; further "Supersedes" formats (58 versions have such a row, in several styles); cross-document replacement such as `DOP-211`; persisting eligibility and wiring it into retrieval | Parsing/catalog — needs a plan and approval |

## 7. Unresolved issues and risks

1. **Two uv installations on PATH.** PowerShell resolves uv 0.11.4
   (`…\Python311\Scripts\uv.exe`) first. Git Bash resolves uv 0.9.24 (`~\.local\bin\uv.exe`) first.
   `required-version` makes the old one fail fast instead of silently rewriting the lock. The fix is the
   user's choice (for example `uv self update` on the old copy, or removing it from PATH); nothing was changed.
2. Any future clone of upstream on a machine whose Git converts line endings will reproduce the CRLF problem
   unless it uses `-c core.autocrlf=false`. Ingestion should verify on-disk hashes against `MANIFEST.json`
   (and release `sha256`) before indexing.
3. The editable install places the project root on `sys.path` via a `.pth` file, so other top-level folders
   (for example `tests`, `docs`) are importable as namespace packages inside `.venv`. This is harmless now;
   revisit if name clashes appear.
4. The README setup clone commands were not executed in this session (the existing clones were reused);
   the URLs and the pinned commit were confirmed with `git ls-remote`.
5. `p1-policypilot/.venv/` is an untracked, ignored environment that predates Task 01; it is unused.
6. The empty, ignored `.env` in the repository root (created outside this workflow) is kept untouched.
7. CI (Task 04) runs only the offline checks on Linux; there is no Windows runner, actionlint runs only
   locally, and `main` is unprotected, so a failing run does not block a push. CI cannot see `p1-policypilot/`; current tests do not need it. Data-dependent tests will
   need a pinned upstream checkout (`-c core.autocrlf=false`) or must stay out of default CI.
8. The offline network guard is a safety net, not a sandbox. It does not cover subprocesses or native sockets
   that bypass Python's `socket` module (for example asyncio's Windows Proactor `ConnectEx`). It also blocks
   loopback, so tests against a local Neo4j must be marked `live` or use fakes.
9. `scripts` is importable in tests through the editable install's project-root `.pth` entry (see item 3).
10. actionlint runs only locally (Docker, pinned by digest); it is not part of CI or `scripts.check`.
11. `astral-sh/setup-uv` v10.4.2 was released on 2026-12-03, one day before pinning. It is an official
    release built by the project's release bot, but it has had little public exposure.
12. **Windows testing limitation (Task 05):** on Windows, every asyncio event loop (including FastAPI's `TestClient`) calls
    `socket.socketpair()`, which Python implements on Windows with one loopback `connect` between two
    sockets it has just created. The offline guard blocks that `connect`, so the 9 API integration
    tests error at setup locally and `scripts.check` fails on Windows. On Linux (CI) `socketpair` is
    native. A narrow guard exception was proposed but not applied (blocked by the tool's safety
    classifier; the user asked not to weaken the guard). Resolved by D30: skipped on Windows only, so
    local Windows checks do not exercise the API; Linux (Docker and CI) does.
13. `httpx2` 2.18.0 was published on 2026-12-04, the day it was added.
14. Uvicorn's own startup and shutdown lines are plain text; only application records are JSON.
15. FastAPI 0.165 requires `opentelemetry-api` 1.46.0, which emits one `DeprecationWarning` per test run;
    FastAPI telemetry is switched off (D28) and nothing is exported.
16. The prediction serializer and evaluation schema remain deferred until
    `.claude/rules/evaluation.md` is supplied (D29). `.claude/rules/ingestion.md` was supplied on
    2026-12-07; lifecycle and status models are scheduled for their own ingestion tasks.
17. Inventory checks are structural only (D32): a scanned or text-less PDF, or an OOXML package
    whose XML is malformed, still counts as `structurally_valid`. Non-UTF-8 HTML is reported as
    `invalid_structure` (none in the supplied corpus). Each file is read fully into memory (largest
    supplied file 1.3 MB).
18. The registry disagrees with the data guide's "one row per file" (365 rows, 364 files): see Task 06
    item 4. The inventory reports the disagreement and does not resolve it.
19. HTML parsing (Task 07) requires UTF-8 and a `<body>` element; images produce no text (no `alt`
    extraction); `rowspan` is reported, not expanded. Email parsing uses the `text/plain` part only;
    attachments and HTML alternatives are not parsed (attachments are listed as warnings). None of
    these occur in the supplied corpus.
20. The supplied threads use one in-body date format (`Mon, Jul 9, 2018 4:18 PM`) that can disagree
    with the envelope `Date` (EML-001: `04:18:00 -0000`). Both are stored as written; metadata
    reconciliation must decide which applies.
21. Reference-clone integrity depends on nothing moving it (see the 2026-12-07 incident). Consider a
    read-only ACL or keeping the clone outside the workspace; not done (needs a user decision).
22. GitHub Pages (pre-existing repository setting, not changed by this workflow) publishes `main:/docs`
    — this status file and the architecture diagram — at `https://manoj10041996.github.io/policypilot-project/`.
    The repository is already public, so nothing new is exposed; keep secrets and PII out of `docs/`.
    Disabling Pages is a user decision.
23. XLSX (Task 08): display formats are not applied (raw values, with a warning); merged ranges keep
    their value in the top-left cell only; shared formulas, pivot tables, data validation and
    defined names are not interpreted; charts and drawings are reported, not extracted. PPTX: text in
    pictures, charts, SmartArt and embedded objects is not extracted; slide-master/layout text and
    alt text are ignored. None of these occur in the supplied corpus.
24. The bold-first-row header rule fits this corpus (13/13 data sheets bold, 13/13 About sheets not);
    other workbooks may mark headers differently and would then have no header mapping.
25. PDF (Task 09A): the parser relies on structure tags for headings, lists and tables. Untagged
    PDFs fall back to paragraphs per page split by line spacing (pdfplumber infers spaces there),
    with a warning; none in the corpus, but the public `data/real/` PDFs are outside Task 09A and
    untested. Bold detection uses the font name ("Bold"); TD `ColSpan`/`RowSpan` attributes are not
    interpreted (rows of unequal width are reported). Header/footer placement uses the page's
    vertical middle. Image-only pages need OCR (Task 09B).
26. DOCX (Task 09A): only explicit run bold marks a header row (a bold table style alone does not);
    text in content controls, text boxes, notes and comments is not extracted (reported); headings
    are recognised by the built-in "Heading 1–6" style names (directly or through `basedOn`).
27. pdfplumber 0.11.11 was published on 2026-11-21, 17 days before it was added. Parsing all corpus
    PDFs takes about 35 s on the development machine (pdfminer character extraction).
28. OCR (Task 09B) does not meet its accuracy targets (held-out: critical tokens 0.908, furniture
    fields 0.843, cell text 0.869, block kind 0.905; metadata fields 0.729 on development pages,
    not measurable on held-out). Causes: ~96 DPI scans (f/t, I/1 and digit confusions in names,
    IDs and narrow cells), words broken inside narrow cells joined with a space, two-digit list
    labels. Every OCR block is therefore `recognized_only` (D57) until the user reviews the 29
    reference transcriptions; the references themselves were written by Claude and are
    unreviewed. Details: `docs/TASK_09B_OCR.md` §10.
29. Metadata extraction (Task 10) reads labelled fields only: document IDs printed only in a
    heading (90 wiki pages) or a title slide (8 decks) are not read, so those rows report
    `registry_only` for `doc_id`; titles are read only from labelled rows (216 `registry_only`).
    Comparison forms are deliberately narrow (whole versions, ISO and "Month D, YYYY" dates, owner
    name before the first comma); anything else is `not_comparable`. The 20 emails carry no
    document metadata. No selection is authoritative; conflicts await later authority rules.

30. Version catalog: DOP-210@v2 and DOP-211@v2 are blocked as identity collisions, including the
    archived official copies, because edited shared-drive copies print the same identity. The
    release-02 DELETE of "Provisional Credit Procedure FINAL.docx" may later remove one claimant;
    clearing a collision needs release application or an explicit decision (not implemented).
31. Version metadata is combined over every location of a version, including unofficial copies:
    POL-001@v3 `status` and `source_system` are `disputed` partly because of its shared-drive
    copy. Over 338 versions: status 80 confirmed, 69 provisional, 76 disputed, 113 unknown;
    effective date 226 confirmed, 105 provisional, 7 unknown. Selected values are Task 10
    comparison forms (case-folded titles, owners, statuses); raw values are in the evidence.
32. The catalog refuses a different baseline rather than migrating: any change to the corpus,
    registry, parsers or OCR transcripts requires building into a new catalog path. There is no
    schema migration yet (`user_version` 1). The build takes about 90 s; the file is about 36 MB.
33. No snapshot or publication date is supplied, so baseline `emitted_at` and `published_at` are
    empty; corpus availability dates are unknown until releases are applied.
34. The provisional classification covers known prefixes only (132 versions `unclassified`, no
    "standard" tier); it is not used for conflict resolution.
35. Real-corpus catalog tests (13, about 130 s) run only locally; CI has no reference corpus.
36. Email identities (Decision B, confirmed): the 20 emails carry `EML-NNN` only as a file-name
    candidate (`email_filename_convention`); no registry, document or documented convention gives
    a version, so they have no `(doc_id, version)` key and cannot be cited as versions until
    evidence or a user decision supplies one. Their canonical text is stored.
37. Authority is provisional (D68): a fixed prefix label that nothing uses for conflict
    resolution; authority rules are a later task.
38. Normalization and fingerprinting (Task 11) are done (D176–D179): fingerprints are
    recomputed for readiness, and the catalog still stores only exact canonical text.
39. No schema migration exists yet (`user_version` 1); the extension procedure is documented
    (Task 13 item 5) but not implemented; the append-only triggers do not stop a deliberate
    `DROP TABLE`.

40. Eligibility is derived for the whole baseline (D180–D185) but decisions are not stored, and `scripts.ask`
    still answers documents from the `CPS-SOP-211` sample only and reads no release state. Catalog versions stay
    `undetermined` (D66).
41. Supersession, open ends and expiry dates must be supplied as established facts; nothing infers
    them. Without baseline derivation, most baseline versions would have an unknown end and be
    ineligible.
42. A checkpoint is a sequence position, not a date: the baseline has no supplied snapshot date,
    so "known at" cannot be compared with calendar dates.
43. Rule-level validity is separate and not implemented: OB-2026-21 v3 is the operative bulletin
    version from 2026-11-28, while its text says the $500 threshold applies from 2026-12-01.
44. Identity reassessment is an input fact; no component produces it. The `DOP-210@v2` collision
    stays blocked, and so does `DOP-211@v2`, by decision, after release 2 removed one copy (D167).
45. Sources can be attached at later checkpoints, but a version's identity (`doc_id`, version) is
    fixed; re-identification of a source is not modelled.
46. **Task 18:** `app/knowledge_graph/lineage_store.py`'s correctness rests on the live Neo4j run
    (no offline behavioral test simulates Cypher); CI has no Docker, so the 7 live tests and the
    database guard's live confirmation run only locally, same limitation as the Task 15/17 live
    tests (item 7). LightRAG's `Neo4JStorage.drop()` leaves its own indexes behind (D115) — the
    live tests account for this, but any future code that calls `drop()` directly must too.
    `recognized_only` OCR text correctly contributes zero regulation links (verified for all 7
    OCR-sourced versions) but this was checked only for the regulation extractor, not re-derived
    independently of it.
47. **Task 19, cache durability.** LightRAG persists its extraction cache in batches, not per call. A hard
    kill therefore lost three finished, already-billed `v2` extractions (re-billed on resume, about
    $0.03). "Preserve checkpoints" holds against a clean failure, not a hard kill.
48. **Task 19, unsettled reservations.** Five reservations ($0.0797) are counted at their estimated
    cost although some or all of those requests may never have been billed; the true spend is between
    $0.7158 and $0.7955. The ledger deliberately errs high.
49. **Task 19, old failed workspace.** `task19sample` is preserved in a failed state (`v1` `failed`, 12
    stored text-chunk rows; checked after the failed reindex: no Pinecone chunk, entity or
    relationship vectors beyond the reserved barrier records, and no Neo4j nodes). It must never be
    queried, restored or reused; it has not been re-checked since.
50. **Task 19, mandatory availability probe.** Every real run pays for a fresh probe (about $0.00003)
    even when it turns out to be an idempotent no-op (D117).
51. **Task 19, thin retrieval evidence.** Two semantic queries (one per version) were run, plus the
    structural checks; this is a smoke test, not a retrieval evaluation. One Pinecone observation is
    unexplained: the reserved barrier record appeared in a query of the relationships namespace but
    not in the chunks or entities namespaces; counts were unaffected.
52. **Task 19, smaller disclosures.** The pilot prompt differed from the production prompt by two
    whitespace newlines, so the pilots were not byte-identical rehearsals; the three seeded cache
    entries were nonetheless verified against the production prompt text. The "14 unconfirmed"
    relationship endpoints are explained by punctuation, not inspected character by character.
    The live test was not re-run after D121. The work was committed on the feature branch
    `feat/sample-indexing` (`1d51ecf`) and merged with `--no-ff` (`d93c45e`), as `CLAUDE.md` §6
    requires. The harness's
    "[exited with code 0]" labels do not reflect Python's exit code, so every state claim above was
    checked directly.
53. **Task 19, hidden environmental dependencies (found by CI, corrected).** Tests that construct
    a real `LightRAG` depend on process state that a developer machine supplies silently: the
    working directory's `.env` (loaded by `lightrag.lightrag` on import) and the tiktoken
    vocabulary cache. Both are now isolated in `test_lightrag_app.py`. Other modules that build
    `LightRAG` pass a stub tokenizer and their own credentials; a credential-free, cold-cache
    Windows run and a Linux container run found no further dependency, but a future test that
    constructs `LightRAG` without them will fail only in CI. Clean-room runs must also use empty
    `TIKTOKEN_CACHE_DIR` and `DATA_GYM_CACHE_DIR`, not only a missing `.env`.
54. **Task 20, cost.** The worst case ($119.86 for 2403 chunks; $145.97 with the provisional versions) is a
    ceiling, not a forecast. The empirical reference ($73.52 / $89.55) divides the whole Task 19 ledger
    (failed pilots, an abandoned run and $0.0797 of unsettled reservations included) by only 26
    chunks of one document family, so it carries large uncertainty. Entity and relationship embeddings
    are an assumed 110 tokens per chunk and merge-summarization calls are not in the combined figure.
    Both exceed the $1.00 cap by two orders of magnitude; a real run needs its own cap and approval.
55. **Task 20, plan hash and the probe.** `output_token_param` is `None` in the plan hash until the paid
    availability probe confirms it, so a hash approved offline does not by itself pin that value (the
    per-version fingerprint does at execution). The dry run reads the Task 19 ledger and the accepted
    manifest `manifest_v2.json` by default for its empirical figure.
56. **Task 20, readiness scope.** `--validate` compares fresh parses with the catalog baseline; it cannot
    detect a defect that both the parser and the catalog share, and it is not a parser accuracy test
    (OCR accuracy still failed, D57). The 111 provisional versions are reconciled but unselected by
    default (D125). The journal protects against a crash, a torn final line and an unknown write state,
    not against a deliberately edited journal; pytest runs on Linux were not repeated for these tests.
57. **Task 20, failure policy limits.** A document-specific failure is still detected only by the three
    exception types in D126 (and their `__cause__`/`__context__` chain); any other error stops the run,
    which is conservative but means a new document-specific error type needs adding there. The
    Pinecone adapter buffers writes, so a storage error is always run-stopping.
58. **Task 21, nothing is eligible for the real corpus yet.** Retrieval takes lifecycle decisions as
    input; the real catalog has no derived facts, so every real version has no decision and is excluded
    (fail closed). Retrieval and enforcement were tested with synthetic documents, hand-written facts and
    file-backed LightRAG with fake embeddings, not with Pinecone or Neo4j.
59. **Task 21, structured inputs.** Claims, scopes, authority ranks and overrides are supplied by the
    caller and must come from a trusted, validated step; the resolver re-checks only that each quoted
    span is verbatim, quotable and eligible. Extracting claims and validating override wording is the
    agent task (D139). **Unverified model assertions must not be passed in as authorized overrides.**
    Values are compared as whitespace- and case-normalized text, so "seven" and "7" count as different
    and the resolver abstains, which is the safe direction.
60. **Task 21, graph paths.** The walk follows edges that may be supported only by ineligible versions.
    Every chunk it returns is still rebuilt from canonical text and filtered, so nothing ineligible
    reaches the context, but a path may be justified only by ineligible evidence. **Future temporal
    retrieval evaluations must include this case** (a graph path whose supporting chunks are all
    ineligible on the date) and report how often it surfaces eligible chunks.
61. **Task 21, over-fetching.** The store applies its own similarity threshold and `top_k` limit
    (at most 1000); `store_exhausted` and `enough` are not claims of complete recall. Each round re-queries
    the store; only the embedding is reused.
62. **Task 21, repeated text.** A chunk whose text occurs more than once has no verified position;
    `occurrence_spans` is capped at 20. The chunk store does not record the occurrence indexed.
63. **Task 21, evidence spans.** Claim and override evidence must lie wholly inside one block, so a span
    crossing blocks is rejected as `not_quotable` even if its blocks are quotable.
64. **Task 21, rule-level dates.** Only document-version eligibility is applied; when a rule inside a
    document takes effect is not modelled (item 43).
65. **Task 21, mixed score scales.** See D138.
66. **Task 21, equal-rank overrides.** Accepted by user decision only when the overriding authority is
    established, the override is authorized (rank at least the overridden claim's), its version and claim
    are temporally eligible, and its scope is no narrower than the overridden claim's (D137).
67. **Task 21, commit boundaries.** `app/retrieval/models.py` serves slices 1 and 2 and has to be
    committed in two parts; commit 4 requires commit 3.

68. **Phase 5, regulation coverage ends 2026-11-23.** A policy date after the snapshot, including
    today, gives insufficient evidence for rule constants and local text. The latest notice date in
    the case database is 2026-11-20.
69. **Phase 5, stored flags disagree with account facts.** In 737 case records the `new_account` flag
    contradicts the 30-day rule applied to first-deposit and transaction dates. The engine follows the
    dates and reports the conflict, so some deadlines differ from the stored periods.
70. **Phase 5, unconfirmed conventions.** Channel `POS` is a point-of-sale debit transaction; a country
    other than `US` is not initiated within a state; the case's `statement_sent_date` is the first
    statement showing the error; day 30 is inside the new-account window; a notice on a closing date
    belongs to the cycle that closes.
71. **Phase 5, not modelled.** Limited Regulation E coverage, the prepaid periodic-statement
    alternative (1005.18(e)), the $50 withholding, the five-business-day honour period, rule-level
    effective dates (item 43), and verbatim verification of an internal target's quote.
72. **Phase 5, rule pinning.** The pinned versions were checked by an automated phrase test; only the
    2019-04-01 versions were also read in full.
73. **Phase 5, live client untested against the real APIs.** A full-text response carries no date, the
    eCFR up-to-date date is not checked, and tables in live text are flattened.
74. **Phase 5, limits of the safeguards.** Identifier masking can be defeated by crafted SQL; the plan
    check depends on SQLite `EXPLAIN` opcodes (its tests pass on Windows and on Linux CI); `prompt_payload` binds only
    code that calls it (a static test flags new uses of free-form SQL).

75. **Lifecycle pilot** (one family) is superseded by the corpus derivation; its results are unchanged.
76. **Lifecycle pilot, a missed retirement is possible.** End statements are found by a word list and
    the document ID. A statement worded differently ("is void"), or naming the document only by its
    title, would not be seen and v2 would stay open.
77. **Lifecycle pilot, verified locally only.** The real-corpus test skips in CI, and the open end
    depends on the OCR transcripts being present (unread scans withhold it).

78. **Phase 6, the relevance filter is not proof.** It blocks known different duties and, for "how
    long" questions, passages with no period. Within one topic it stays broad: on `CPS-SOP-211` v2,
    32 of 241 sentences pass for "post provisional credit", including a metadata row. The model
    chooses among them and nothing verifies that its choice answers the question.
79. **Phase 6, the filter can refuse a right passage** that words a duty differently, or a table row
    or list item whose duty is named only in a heading or lead-in sentence.
80. **Phase 6, rules routing is literal.** An unusual phrasing can take the wrong route or miss a
    refusal; action requests are recognised by wording only. No tool can change data either way.
81. **Phase 6, live paths smoke-tested only.** One regulation and one document question passed (2026-12-12);
    accuracy, refusals, retries, timeouts and failures on the live path are untested.
82. **The budget guard's estimate is not an upper bound.** It assumes about four characters per token;
    the document smoke test sent 4,639 input tokens against roughly 3,760 assumed. The unused output
    allowance covered it.
83. **Failed or timed-out OpenAI calls leave no usage record**, so `artifacts/ask/usage.jsonl` can
    understate spend.
84. **Known gap, left unfixed by user decision:** the live Task 19 test
    (`tests/integration/test_task19_workspace_live.py`) still starts LightRAG without the Neo4j guard,
    so with `NEO4J_DATABASE` unset it can guess a database name. Do not run it without setting one.
85. **Releases, nothing answers from a release state yet.** `scripts.ask` reads the baseline sample
    only. Wiring a checkpoint into retrieval is the next step before release evaluation.
86. **Releases, the index is not a retrieval index.** Hash embeddings and no extraction: it verifies
    which versions are added and removed, not search quality. A real index of release content needs
    its own budget approval; a rerun after a failure would repeat unfinished paid work.
87. **Releases, the supplied DELETE purges nothing from an index**, because its version is a blocked
    collision that was never indexed. Purging is covered by synthetic tests and a scratch-only
    made-up DELETE of the memo.
88. **Releases, lifecycle coverage** (only touched families) is closed: release states add events on top of
    the corpus baseline facts.
89. **Releases, one writer.** Runs on one state folder must not overlap. Fact derivation re-reads
    every baseline file per touched family (about 5 s for a release state).

## 8. Missing implementation components

| Component | Target | Phase |
|:--|:--|:--|
| Remaining test suites | `tests/integration`, `regression`, `end_to_end` | Foundation onward |
| Claude Code settings, rules, hook | `.claude/` | Deferred; user-supplied |
| Answer evaluation runs (runner and scorer implemented, Phase 8 slice 1; no paid or official run yet) | `app/evaluation/`, `scripts/run_evaluation.py` | Evaluation |
| Persisted eligibility (baseline facts are derived corpus-wide on demand, D180–D185; nothing is stored) | `app/lifecycle/`, `app/storage/` | Parsing/catalog |
| Pinecone LightRAG adapter (implemented; verified offline and by seven live smoke tests, Task 17; merged and pushed, CI success); native Neo4j graph storage for LightRAG, with a database guard and workspace isolation (implemented and verified offline and against the live container, Task 18; merged and pushed, CI success) | `app/storage/` | Storage compatibility |
| Indexing and retrieval; Task 19 added a two-version sample indexing path (`app/ingestion/chunking.py`, `app/ingestion/sample_indexing.py`, `app/retrieval/`, `scripts/ingest.py`; merged and pushed, CI success; no bulk indexing, no retrieval orchestration); Task 20 added offline corpus readiness (`--validate`), `--all --dry-run` planning and recoverable, failure-isolating execution of named versions (merged and pushed, CI success; full-corpus execution disabled pending Task 11, compatibility verification and budget approval); `app/knowledge_graph/` now holds code-only lineage/regulation link extraction and Neo4j storage for them (Task 18), not yet wired into retrieval; Task 21 added offline candidate retrieval, as-of enforcement and conflict resolution (`app/retrieval/models.py`, `canonical.py`, `vector.py`, `graph.py`, `eligible.py`, `conflicts.py`; merged and pushed, CI success; lifecycle decisions are injected, no real corpus wiring) | `app/retrieval/`, `scripts/ingest.py` | Indexing/retrieval |
| Deadline, SQL and regulation tools (implemented and verified offline, Phase 5; merged and pushed, CI success; called by the Phase 6 workflow (merged); live eCFR smoke test and focused evaluations pending) | `app/tools/` | Tools |
| Agent, answer generation, citation validation (Phase 6 first slice: implemented and tested offline, merged; one live smoke test per model route) | `app/agent/`, `app/generation/`, `app/prompts/` | Agent/answers |
| Change feed processor (implemented and verified offline on `feat/change-releases`, merged and pushed, CI success; production index and query wiring pending) | `app/lifecycle/`, `scripts/apply_changes.py` | Releases |
| Ask endpoint and ask CLI (health endpoint exists) | `app/api/`, `scripts/ask.py` | Evaluation/API |
| Docker | `Dockerfile`, `compose.yaml`, `.dockerignore` | Storage/API |
| Submission deliverables | `submission/` | Submission |
| Frontend (optional) | `frontend/` | Deferred |
