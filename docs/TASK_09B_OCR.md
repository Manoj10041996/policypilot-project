# Task 09B — OCR for the scanned PDFs (plan, decisions, acceptance criteria, progress)

Branch: `feat/ocr-scanned-pdfs` (uncommitted until the user approves). This file is the resume point
for Task 09B: read it before touching `app/ingestion/ocr/`, `pdf_ocr_parser.py`, `scripts/ocr_*.py`,
`docker/ocr/`, `compose.yaml` or `artifacts/ocr*`.

## 1. Scope

OCR for the 7 image-only PDFs of the corpus (83 pages; one 935×1210 grayscale JPEG per page, about
96–110 DPI): CT-2018-01, CT-2020-02, IA-2021-07, CT-2023-03, CT-2025-02, IA-2025-02, QA-RPT-2025.
Output is the shared `ParsedDocument` contract. Out of scope: metadata extraction/reconciliation,
chunking, indexing, retrieval, citations validation in answers.

## 2. Design (built in the first 09B session; reconstructed from the code on 2026-12-08)

The first session's approved plan was not saved; this section records what the code implements.

| ID | Decision |
|---|---|
| O1 | Recognition runs only in the pinned container `policypilot-ocr:1` (`docker/ocr/Dockerfile`): uv base image by digest, Debian snapshot `20261207T000000Z`, Tesseract `5.5.0-1+b1`, tessdata_best `eng` at commit `e12c65a…` checked by SHA-256 (Apache-2.0), Python packages from `uv.lock`; no network, read-only root, unprivileged user, corpus mounted read-only. `docker compose run --rm ocr` (profile `ocr`). |
| O2 | Two stages: recognition (`runner`, `preprocess`, `tesseract`) writes one `OcrTranscript` per input SHA-256 to `artifacts/ocr/transcripts/`; layout and parsing (`layout`, `pdf_ocr_parser`) run anywhere from the transcript. |
| O3 | Every transcript carries a fingerprint of input bytes, all settings, engine/Leptonica versions, model hash, container package list hash, thread limit and the hash of the recognition code (`PIPELINE_MODULES`). A stale or mismatched transcript is refused, never used silently. |
| O4 | Citation eligibility per block: `source_text` (text layer), `source_verified` (OCR text equal to a *reviewed* reference transcription), `recognized_only` (all other OCR text). OCR confidence is evidence only and never changes eligibility. Accuracy status (`unmeasured`/`measured_passed`/`measured_failed`) is separate from parse status and eligibility. |
| O5 | The text-layer parser `parse_pdf` still refuses scans with "OCR required"; OCR is a separate parser (`pdf-ocr`, version 1). |
| O6 | Accuracy is measured against reference transcriptions written by reading the page images (never from OCR output), with pre-registered targets in `app/ingestion/ocr/accuracy.py` (`TARGETS`). Targets are never lowered to make a run pass. |
| O7 | References keep `review_status = pending_user_review` until the user reviews them; results on unreviewed references are reported as *provisional*. |

## 3. Corrections approved by the user (2026-12-08, second 09B session)

1. The 10 previously evaluated held-out pages become development/regression pages. Fresh held-out
   pages are selected for one final independent evaluation.
2. Priorities: metadata field accuracy, critical values, names, table cell accuracy.
3. Running headers/footers: measure metadata-field accuracy (document ID, version, owner) separately
   from exact full-line accuracy; keep the raw recognised text and keep reporting `furniture_exact`.
4. No silent correction of OCR canonical text with registry values, fuzzy matching or an LLM. Fuzzy
   matching may locate metadata candidates but never establishes their correctness.
5. Fix transcript concurrency: atomic writes plus a complete-generation consistency check and a
   writer lock.
6. Run the Docker OCR integration test (`pytest -m ocr`).
7. All reference transcriptions stay unverified (`pending_user_review`) until the user reviews them.
8. Verify source spans before any OCR text becomes eligible for exact citation.
9. Keep this plan, decisions, criteria and progress in project documentation.
10. At most two focused tuning iterations, then report remaining limitations.

Freeze code and configuration before evaluating the fresh held-out pages. Do not lower targets or
declare failed metrics successful. Stop before commit, merge or push.

## 4. Fresh held-out selection rule (registered before tuning iteration 1)

Candidates: pages not among the 15 original reference pages. Selection uses structure only (ruled
table counts stored in the transcripts), never recognised text. For each of the 7 scans pick:

- **table page**: the candidate page with the most detected ruled tables (ties: lowest page number);
- **prose page**: among candidate pages with no detected table, the page with the lowest
  `sha256("09B-heldout-v2:<DOC>:<page>")`.

That gives 14 pages. No page-1 metadata table remains unsampled (all 7 page-1s are in the original
15), so the fresh held-out set cannot measure `metadata_fields`; it is reported as not measured
there, and page-1 metadata accuracy rests on the (now development) original pages only.
References for the fresh pages are written from the page images after the code is frozen, without
viewing OCR output for those pages, and are marked `pending_user_review`.

## 5. Acceptance criteria

- A. `uv run python -m scripts.check` passes (format, lint, strict mypy, offline tests).
- B. `uv run pytest -m ocr` (Docker container test) passes against the rebuilt image.
- C. Transcript store: unique temp file + fsync + atomic rename; a writer lock (exclusive create);
  a generation manifest written `writing` before and `complete` after a full successful run;
  readers refuse a missing/incomplete generation, a transcript whose fingerprint differs from the
  generation, and a generation that changed while reading. Unit tests cover each case.
- D. New furniture-field metric (`furniture_fields`: document ID, version, owner from running
  headers/footers, compared exactly) reported alongside the unchanged `furniture_exact`; raw
  furniture text unchanged in `ParsedDocument.headers`. Candidate location may be fuzzy; the value
  comparison is exact.
- E. `source_verified` requires a one-to-one, in-order match to a reviewed reference block of the
  same page and kind, and the block's canonical span must equal its text; a span helper reports
  whether a character span is exactly quotable. With all references pending review, no corpus block
  is `source_verified`.
- F. All 29 reference pages (15 original + 14 fresh) are `pending_user_review`.
- G. Accuracy reports: development (the 15 original pages) and held-out (the 14 fresh pages,
  measured once after the freeze); every missed target reported as failed; nothing lowered.

## 6. Progress log

- 2026-12-08 (session 1): design O1–O7 implemented; container built (`policypilot-ocr:1`);
  15 references written; development and held-out measured at 08:05 (both *provisional: failed*;
  held-out: body CER 0.0055, critical tokens 0.881, metadata 0.714, furniture exact 0.0, table
  shape 0.909, cell assignment 0.903, cell text 0.807, block kind 0.939).
- 2026-12-08 (session 2): a stale-transcript test failure was traced to the OCR container
  rewriting transcripts while the tests read them (motivates correction 5). Development metrics on
  regenerated transcripts unchanged (body CER 0.0015, critical 1.0, metadata 0.765, furniture exact
  0.0, table shape 1.0, cell assignment 1.0, cell text 0.928, block kind 0.986).
- 2026-12-08 (session 2, continued): corrections 1–10 implemented and measured — see §7–§10.
- 2026-12-08: user accepted Task 09B as restricted capability (§11, D57) and approved the three
  downstream rules; OCR tuning stopped. A truncated `tests/integration/test_parse_corpus_html_eml.py`
  (changed outside the session) was backed up to `artifacts/backups/` and restored. Full gate:
  663 passed, 10 skipped (9 Windows API tests per D30, 1 symlink test), 2 `ocr` deselected;
  `pytest -m ocr` 2 passed. Committed as `cca81a6`, merged into `main`
  with `--no-ff` as `6f1d084`, pushed; CI run 48135867258 success (636 passed, 37 skipped).

## 7. Status of the corrections (2026-12-08)

| # | Correction | Status |
|---|---|---|
| 1 | Old held-out → development; fresh held-out | Done. The 10 pages carry `role = development`, `former_role = held_out`; the 08:05 report is kept as `accuracy/report_held_out_2026-12-08T0805_superseded.json`. 14 fresh pages chosen by the §4 rule (`artifacts/ocr_reference/heldout_v2_selection.json`). |
| 2 | Priorities | Tuning iterations judged on metadata, critical tokens, names (furniture fields) and cells first. |
| 3 | Furniture fields metric | Done: `app/ingestion/ocr/furniture.py`, `PageResult.furniture_fields_*`, metric `furniture_fields`; `furniture_exact` unchanged; raw header/footer text unchanged in `ParsedDocument.headers`. |
| 4 | No silent correction | Kept: values are verbatim; only label location is tolerant (difflib ≥ 0.8). No registry, dictionary or model input. |
| 5 | Concurrency | Done: unique temp + fsync + rename; `writer.lock` (O_EXCL); `generation.json` (`writing` → `complete`/`failed`, fingerprints verified by read-back); `load_generation_transcripts` refuses missing/unfinished/failed generations, a held lock, fingerprint mismatches and a record that changed while reading. Readers switched: `scripts.ocr_accuracy`, corpus OCR test, container test. |
| 6 | Docker OCR test | Done: `uv run pytest -m ocr tests/integration/test_ocr_container.py` — 2 passed (reproducible recognition; a host-held lock stops the container run through the bind mount). |
| 7 | References unverified | All 29 references `pending_user_review`. |
| 8 | Source spans | Done: references carry `image_sha256` (checked against the image file and the transcript page); verification needs a reviewed reference of the same page image and aligns blocks one-to-one in reading order; `ParsedDocument.quotable_block(start, end)`; OCR parser version 2. |
| 9 | Documentation | This file; pointer in `DEVELOPMENT_STATUS.md`. |
| 10 | Two tuning iterations | Done (§8); tuning stopped. |

## 8. Tuning iterations (development pages only)

1. **Region re-recognition** (whole-cell crops, word-bounded crops, isolated-speck removal; PSM 6/7):
   cells exact 231/272 page-level vs 233/272 whole-cell (errors traded, e.g. fixed "Eftective",
   new "version", "I1A-2025-02", speck noise). **Rejected**: no reliable gain.
2. **Global scale/thresholding sweep** (scale 2.0/2.75/3.5/4.0, thresholding 0/2; dpi = 110 × scale),
   then end-to-end on the 15 development pages. **Adopted scale 2.0 / dpi 220**: body CER
   0.0038 → 0.0019, table shape 0.933 → 1.0, cell assignment 0.928 → 0.957, cell text 0.837 →
   0.866, block kind 0.959 → 0.971; critical tokens (0.916) and metadata (0.729) unchanged; no
   metric worse. 3.5/4.0 lose tables (rule detection is pixel-tuned).

## 9. Freeze and results

Frozen before the held-out measurement: `artifacts/ocr_reference/freeze.json` (SHA-256 of 21
recognition/parsing/measuring/runtime files, `OcrSettings`, `TARGETS`, transcript generation
`f06bc7aaa3bcbe46907f0983a7012831` and its 7 fingerprints); verified unchanged immediately before
the development and the held-out runs. Held-out measured once.

| Metric | Target | Development (15 pages) | Held-out (14 fresh pages) |
|---|---|---|---|
| body_cer | ≤ 0.01 | 0.0019 pass | 0.0048 pass |
| critical_tokens | ≥ 1.0 | 0.916 **fail** | 0.908 **fail** |
| metadata_fields | ≥ 1.0 | 0.729 **fail** | not measured (no page-1 left) |
| furniture_exact | ≥ 0.95 | 0.0 **fail** | 0.0 **fail** |
| furniture_fields | ≥ 1.0 | 0.880 **fail** | 0.843 **fail** |
| table_shape | ≥ 1.0 | 1.0 pass | 1.0 pass |
| cell_assignment | ≥ 1.0 | 0.957 **fail** | 0.956 **fail** |
| cell_text_exact | ≥ 0.95 | 0.866 **fail** | 0.869 **fail** |
| block_kind | ≥ 0.95 | 0.971 pass | 0.905 **fail** |

Both reports are *provisional: failed* (references unreviewed). All 1,609 corpus OCR blocks are
`recognized_only`. Targets were not changed except for adding `furniture_fields` (≥ 1.0) before
the held-out run.

## 10. Remaining limitations

- Character recognition at ~96 DPI: f/t/h confusions in names and words ("Iteoma", "Eftective",
  "Classihcation"), I/1 in document IDs ("1A-2021-07"), digits in dense narrow cells ("21.5%" for
  27.5%, "iis" for 118), case ("Needs improvement"). Metadata and critical-token targets (1.0) are
  not met; OCR text is therefore not exactly quotable until a person reviews it.
- Running headers/footers: separators (·, —) are never exact (`furniture_exact` 0.0); the fields
  inside are right 84–88% of the time (IA→1A misreads, a few missing fields).
- Words broken inside narrow cells without a hyphen are joined with a space ("Workstr eam");
  geometry cannot tell such a break from a word boundary, and dictionary repair would be a silent
  correction (excluded).
- Held-out block kinds: two-digit numbered list items (16.–19., 31.–33.) are not separated from
  their labels or merged wrongly (17 list items not found as one list-item block).
- `metadata_fields` has no independent held-out measurement: every page 1 was used earlier.
- References were written from the images by Claude and remain unreviewed; several record
  readings the scan cannot settle (dash lengths, curly vs straight apostrophes, "Goods/services").

## 11. Acceptance decision (user, 2026-12-08)

Task 09B is accepted as a **restricted-capability implementation, not an accuracy-passed
implementation**. Implementation criteria A–F are met; criterion G (accuracy targets) is
**failed** and stays recorded as failed (§9). No further OCR tuning or expansion at this stage.
The frozen reports (`artifacts/ocr_reference/accuracy/report_development.json`,
`report_held_out.json`), `freeze.json`, the superseded 08:05 report and §10 are preserved
unchanged. All 29 references remain `pending_user_review`; nothing marks them reviewed
automatically.

### Downstream contract for OCR text (binding for Task 11 onward)

| Eligibility | May be used for | Must not be used for |
|---|---|---|
| `source_text` (text layer, DOCX, HTML, …) | everything | — |
| `source_verified` (OCR span matching a user-reviewed reference of the same page image, `ParsedDocument.quotable_block`) | eligible evidence, exact citations | — |
| `recognized_only` (all other OCR text — currently every OCR block) | locating candidate evidence (search, retrieval candidates, pointing a reviewer at a page) | independently supporting a factual answer; exact citation quotes; authoritative metadata (document ID, version, dates, owner, status); trusted knowledge-graph entities or relationships |

Consequences for later stages (the first three approved by the user on 2026-12-08 as part of D57):

- Normalization/fingerprinting (Task 11) and the catalog must carry `citation_eligibility` with
  every block and every derived chunk; a chunk mixing eligibilities takes the weakest.
- Metadata extraction must not take values from `recognized_only` text as authoritative; such a
  value may only be stored as an unverified candidate with its OCR provenance.
- Graph indexing must not create trusted entities/relationships from `recognized_only` chunks; if
  they are indexed for recall, their contributions are flagged and resolve only to candidate pages.
- Answer generation: a `recognized_only` chunk may lead retrieval to a page, but the answer needs
  eligible evidence (`source_text` or `source_verified`); otherwise it reports missing evidence.
- Reference transcriptions, page images and generated transcripts stay under `artifacts/`
  (ignored by Git), never committed.

## 12. Next steps

1. User review of the 29 references (`artifacts/ocr_reference/pages/`, images beside them); only
   reviewed references can make OCR text `source_verified`.
2. Commit Task 09B only after approval; then Task 11 (normalization and fingerprinting).
