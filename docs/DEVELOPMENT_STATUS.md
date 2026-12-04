# PolicyPilot — Development Status

Last verified: 2026-12-04 (Task 01 — repository preparation). Update this file at each phase boundary.

## 1. Scope

PolicyPilot is a learning project: an agentic RAG and knowledge-graph assistant for the
fictional Harborline Bank disputes team. Requirements come from the upstream brief
(`p1-policypilot/PROBLEM_STATEMENT.md`, `p1-policypilot/docs/*.md`); working rules are in
`CLAUDE.md`; the approved architecture is `docs/policy-pilot-final.drawio.html`.

Task 01 established instructions, workspace layout, reference-data integrity and this status
record only. **No application code exists yet.**

## 2. Workspace

| Item | Value | How verified |
|:--|:--|:--|
| Implementation repository | `C:\policypilot-project`, branch `main`, no commits yet | `git status --short --branch` |
| Writable remote | `origin` → `https://github.com/Manoj10041996/policypilot-project.git` (empty) | `git ls-remote origin`; `git push --dry-run` of a test ref succeeded, nothing sent |
| Reference repository | `p1-policypilot/` — read-only, ignored by the implementation repo | `git check-ignore -v p1-policypilot` |
| Reference remote | `origin` → `https://github.com/fnusatvik07/p1-policypilot.git` (upstream; never push) | `git -C p1-policypilot remote -v` |
| Reference commit | `799585d2cd0dd240c52252346fb61a0a59f85c59` (= `origin/main`), working tree clean | `git -C p1-policypilot status --short --branch` |
| Reference line endings | repository-local `core.autocrlf=false` (system config still `true`; global unset) | `git -C p1-policypilot config --local --get core.autocrlf` |
| Architecture diagram | `docs/policy-pilot-final.drawio.html`, 77,992 bytes, SHA-256 `fba7feff1c38f278bafcc9425bbdc9355c4333d4de764cc8402823778edb8c4f` | `sha256sum`; unmodified since 2026-12-04 06:35 |

### Installed tools

| Tool | Version |
|:--|:--|
| Claude Code | 2.1.336 (requirement: ≥ 2.1.295) |
| uv | 0.11.4 |
| Python (`.venv`, uv-managed CPython) | 3.13.12 |
| Docker Compose | v5.4.0 |
| Git | 2.53.0.windows.1 |
| GitHub CLI (`gh`) | not installed (not required so far) |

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

## 3. Completed work (Task 01)

1. Verified upstream documents, folders, architecture diagram, remotes, branch and working trees.
2. Made `CLAUDE.md` standalone (no imports, no `.claude/` dependency) and aligned it with the
   actual workspace, reference-data paths, Python 3.13 and the line-ending rule.
3. **Restored the reference checkout's original bytes** (details in section 5):
   - 306 supplied text files had been checked out with CRLF line endings although upstream stores them
     with LF, because the system Git config sets `core.autocrlf=true`.
   - With the repository-local `core.autocrlf=false` set by the user, those files were rewritten from the
     committed objects of `799585d` (`git checkout-index -f`) and the index metadata was rebuilt
     (`git read-tree HEAD`, `git update-index --refresh`).
   - No re-clone was needed, nothing was deleted, and global and system Git config were not changed.
4. **Restored `p1-policypilot/.gitignore`** from `799585d` (user-approved). The manual copy had the same 13
   rules as upstream; it differed only by CRLF line endings and a missing final newline.
5. **Extended the root `.gitignore`** (existing rules kept) with `.env.*`, `*.env`, `!.env.example`,
   `*.pyc` and `.cache/`.
6. Recorded decisions, verification results and missing components here.

## 4. Decisions

| # | Decision | Reason |
|:--|:--|:--|
| D1 | `C:\policypilot-project` is the implementation repo; `p1-policypilot/` is a separate, ignored, read-only reference clone | User decision; keeps supplied data out of our history and unchanged |
| D2 | Python 3.13 (3.13.12), keeping the user-created uv project and `.venv`; no `uv init`/re-creation | User decision; supersedes the original 3.12 rule |
| D3 | `CLAUDE.md` is standalone: no imports, no `.claude/` dependency | Task 01 requirement |
| D4 | `.claude/` settings, rules and hooks deferred; not created by Claude | User decision; phase gates in `CLAUDE.md` still require the rule files before ingestion, evaluation and frontend work |
| D5 | Application code reads supplied data through a configurable reference root, not hard-coded paths | Reference clone lives outside the tracked tree |
| D6 | Reference clone keeps repository-local `core.autocrlf=false`; corrected in place rather than re-cloned | Byte-exact source text is required for SHA-256 checks and verbatim quotes; in-place repair was sufficient and verifiable |
| D7 | `.env.example` is trackable but not created yet | Created in the foundation task with placeholders only |
| D8 | Stack and architecture unchanged from `CLAUDE.md` and the diagram | No change requested |

## 5. Verification results

| Check | Before corrections | After corrections |
|:--|:--|:--|
| Tracked reference files whose on-disk bytes differ from commit `799585d` (628 tracked) | 307 (306 LF→CRLF, plus `.gitignore`) | **0** |
| Index vs working-tree line-ending class mismatches (`git ls-files --eol`) | 307 `i/lf w/crlf` | **0** |
| `data/real/MANIFEST.json`, on-disk SHA-256 (218 files) | 54 ok, 164 mismatch | **218 ok, 0 mismatch** |
| `MANIFEST.json` itself | unchanged | unchanged (blob `3b465d9`, same as HEAD) |
| Release files, on-disk SHA-256 vs `events.jsonl` | 5/5 ok (binary `.docx`) | **5/5 ok**; 2 RETIRE/DELETE events carry no file |
| `git -C p1-policypilot status --short` | ` M .gitignore` (index metadata also stale) | **clean**, `main...origin/main` |
| Reference `HEAD` | `799585d` | `799585d` |
| Root `.gitignore` | `.env.local`, `secrets.env`, `*.pyc`, `.cache/` not ignored | all ignored; `.env.example` trackable (17 ignore and 9 trackable sample paths checked with `git check-ignore -v --no-index`) |
| Secret-pattern scan of the files proposed for the first commit | — | 0 matches |

Remaining CRLF files are **original upstream content**, not checkout artefacts: 16 CSV files are
stored with CRLF (`data/db/csv/*.csv`, `data/registry/dms_export.csv`, three `data/real/**/index.csv`
or `versions_index.csv`, `data/real/calendar/us_federal_holidays.csv`) and
`data/real/cfpb-enforcement/index.csv` is stored with mixed endings. Parsers must accept both.

## 6. Pending work

| Item | When |
|:--|:--|
| First commit and push of the implementation repository | Awaiting user approval |
| `.env.example` (placeholders only) | Foundation |
| Line-ending policy for the implementation repo (`.gitattributes`); the system `core.autocrlf=true` currently normalises our text files to LF on commit | Foundation |
| CI access to reference data: clone upstream at `799585d` with `-c core.autocrlf=false`, or keep data-dependent tests out of default CI | Foundation |
| `.claude/` settings, rules and hook | When supplied by the user |

## 7. Unresolved issues and risks

1. Any future clone of upstream on a machine whose Git config converts line endings
   will reproduce the CRLF problem unless it uses `-c core.autocrlf=false`. Ingestion should verify
   on-disk hashes against `MANIFEST.json` (and release `sha256`) before indexing and fail if they differ.
2. `p1-policypilot/.venv/` is an untracked, ignored environment that predates this task; it is unused and left untouched.
3. `gh` is not installed; GitHub operations beyond `git` (PRs, Actions status) will need it or the web UI.

## 8. Missing implementation components

| Component | Target | Phase |
|:--|:--|:--|
| Package skeleton and settings (incl. reference root) | `app/`, `app/core/` | Foundation |
| Lint/type/test configuration, `live` marker | `pyproject.toml` | Foundation |
| Local check command | `scripts/check.py` | Foundation |
| Tests | `tests/unit`, `integration`, `regression`, `end_to_end` | Foundation onward |
| CI | `.github/workflows/` | Foundation |
| Environment template | `.env.example` | Foundation |
| Claude Code settings, rules, hook | `.claude/` | Deferred; user-supplied |
| Evaluation skeleton | `app/evaluation/`, `scripts/run_evaluation.py` | Foundation |
| Parsers and metadata catalog | `app/ingestion/`, `app/storage/` | Parsing/catalog |
| Lifecycle and version eligibility | `app/lifecycle/` | Parsing/catalog |
| Pinecone LightRAG adapter, Neo4j | `app/storage/`, `compose.yaml` | Storage compatibility |
| Indexing and retrieval | `app/retrieval/`, `app/knowledge_graph/`, `scripts/ingest.py` | Indexing/retrieval |
| Deadline, SQL and regulation tools | `app/tools/` | Tools |
| Agent, answer generation, citation validation | `app/agent/`, `app/generation/`, `app/prompts/` | Agent/answers |
| Change feed processor | `app/lifecycle/`, `scripts/apply_changes.py` | Releases |
| API and ask CLI | `app/api/`, `app/main.py`, `scripts/ask.py` | Evaluation/API |
| Docker | `Dockerfile`, `compose.yaml`, `.dockerignore` | Storage/API |
| README with verified commands | `README.md` | When commands work |
| Submission deliverables | `submission/` | Submission |
| Frontend (optional) | `frontend/` | Deferred |
