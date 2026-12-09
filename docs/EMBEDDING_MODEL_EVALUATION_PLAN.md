# Embedding model evaluation plan (approved with corrections 2026-12-09; not executed)

Status: **the plan is approved; execution is not authorised.** Nothing here has been run. No OpenAI,
Pinecone or other paid, live or cloud call has been made. The dollar amounts in section 7 are
estimates, **not authorisation to spend**.

**Rules:** this plan follows `.claude/rules/evaluation.md`. It is a retrieval (embedding) comparison:
it produces no answers or citations, so answer and citation gates do not apply (rules section 3). It
uses deterministic scoring only; no AI judge, and no gold sent anywhere.

**Implementation status (offline infrastructure only).** `app/evaluation/` and
`scripts/run_embedding_eval.py` implement the split builder, dataset loader, temporary chunker,
relevance labels (three matching tiers), dry-run artifact writer (`dry-run --out DIR`), derivation
validation, cache identities, budget guard, metrics, decision rule,
runner and reports, tested with synthetic fixtures and a fake embedding client. **Explicitly
pending:** the real split manifest (`app/evaluation/splits/` is empty; creating it needs approved
access to the real dataset), the real-corpus dry run, the real provider client (the OpenAI SDK is not
installed and `run` is refused) and every paid, live or cloud call.

**Dependency.** NumPy is a direct dependency (`numpy>=2.5.5`, locked 2.5.5, already a transitive
dependency of LightRAG) because exact brute-force cosine retrieval, vector shortening and the
bootstrap need vectorised arithmetic. It was added on `feat/embedding-eval-infrastructure` only.
Task 17 also changes `pyproject.toml` and `uv.lock`, so the second branch to merge will have a
dependency-file conflict; it is resolved by keeping both sets of dependencies and re-running
`uv lock`, then `uv lock --check` and `uv sync --locked`.

**Still required before execution (each a separate approval)**

1. Approved access to the real dataset, to register the split manifest and run the real-corpus dry
   run (section 10, steps 1-2).
2. The model availability check (section 10, step 3), and building the real provider client.
3. Verification of the actual OpenAI API project's data-sharing and retention settings, then approval
   of the data egress (section 8) and of the paid run with its maximum budget (section 7).
4. Task 11 (normalisation and chunking) is not built; this plan uses one fixed temporary chunker so
   candidates are compared like for like. It does not decide the production chunking.

## 1. Question to answer

Which embedding configuration should fill the permanent 1024-dimension `policypilot` index? The
provisional choice is `text-embedding-3-large` at 1024 dimensions. The evaluation compares it with the
cheaper model at the same dimension and measures what the 1024-dimension limit costs. The index
dimension cannot change, so any meaningful or inconclusive loss from reducing to 1024 is escalated to
the user **before the physical Pinecone index is finalised**.

## 2. Candidates, derivation and its validation

| Id | Model | Dimensions | Role |
|:--|:--|:--|:--|
| A | `text-embedding-3-large` | 1024 | Provisional production choice |
| B | `text-embedding-3-small` | 1024 | Cheaper alternative (fits the index) |
| C | `text-embedding-3-large` | 3072 | Ceiling reference (does not fit the index) |
| D | `text-embedding-3-small` | 1536 | Reference for B (does not fit the index) |

All four are retained. Two paid embedding runs are needed: large at its native 3072 and small at its
native 1536. The 1024-dimension vectors (A, B) are derived locally by keeping the first 1024 values and
**L2-normalising every shortened vector** (OpenAI's documentation supports manual shortening followed
by normalisation).

**Derivation validation (acceptance criteria fixed before running).** For each model, 20 chunk texts
(fixed by hash order) are also embedded through the API with `dimensions=1024`. All of the following
must hold for both models:

1. Cosine similarity between each derived vector and its API vector is at least 0.999 for every one
   of the 20 texts (the minimum is reported, not just the mean).
2. Both vectors have norm within 0.001 of 1.
3. Ranking consistency: using each of the 20 texts in turn as a query against the other 19, the top 5
   neighbours and their order are identical under derived and API vectors (ties broken by text hash).

If any criterion fails, **stop**: no fallback runs automatically. The failure is reported and approval
is sought for direct 1024-dimensional API requests, with a revised cost.

## 3. Datasets, split and held-out isolation

* **Retrieval pool:** baseline catalog canonical texts (362). Excluded: the 7 `recognized_only` OCR
  texts and the 20 emails with no `(doc_id, version)` key. About 335–355 texts (about 4.0 M
  characters, 1.0 M tokens) remain, including near-duplicate versions and unofficial copies.
* **Queries:** the question string only, from `p1-policypilot/eval/questions_public.jsonl` (117). The
  7 `unanswerable` questions have no evidence and are excluded from retrieval scoring.
  `requires: change_feed` questions (3) are excluded if no cited version is in the baseline pool;
  `requires: database` questions (7) are kept and reported separately.
* **Frozen split, before any model comparison:** deterministic 70/30, stratified by `qtype`,
  registered in `app/evaluation/splits/` as an ID-only manifest (the actual IDs, dataset SHA-256,
  algorithm and seed) with a test that recomputes it. A change needs your approval.
* **Isolation:** configuration selection uses development questions only. Held-out results are not
  inspected until the selection and configuration are frozen. **Held-out question embeddings are
  generated only in the approved confirmation stage** (a small extra call), never earlier. If
  held-out data is later used for development, it is disclosed as no longer independent.

## 4. Chunking and relevance labels

* **Temporary chunker, identical for all candidates:** deterministic, about 1,200 characters with 150
  overlap, breaking on paragraph or heading boundaries where possible; every chunk keeps its exact
  `(doc_id, version)` and character offsets. About 3,000–3,600 chunks. The chunk set is fingerprinted
  (SHA-256 per chunk and for the set).
* **Labels (derived locally; never sent anywhere):**
  * Each cited quote is located **only in the text of its exact cited `(doc_id, version)`**; a match in
    another version or document never counts, and `doc_id` is never matched alone.
  * **Three ordered matching tiers** (approved 2026-12-09 after the real dataset showed that 20 of 78
    answerable development questions had quotes written with formatting that the canonical text
    lacks); the first tier with any occurrence decides, and every tier is reported separately:
    1. exact; 2. whitespace-normalised (offset map); 3. **controlled markup-insensitive**
    (`app/evaluation/embedding/markup.py`). The third tier ignores formatting syntax only: Markdown
    emphasis, table pipes and separator rows, heading and block-quote markers, list markers and
    enumerators before a letter, bullet glyphs, spaces before closing punctuation, and typographic
    quote and dash variants. It never removes digits (except a list enumerator such as `1.` before a
    letter), signs (`-5`, `10 - 5`, a typographic minus), amounts, dates, percentages, hyphens in
    identifiers or any other content, and it stays case-sensitive. A normalised quote needs at least
    8 letters or digits. It is used only to generate evaluation labels; no parser, canonical text,
    catalog or production citation validation changes. No fuzzy, semantic or model-based matching.
    Offsets are mapped back to the original canonical text, and exact `(doc_id, version)` identity is
    required at every tier. Coverage is reported for exact only, exact plus whitespace, and all
    three tiers, as sensitivity checks.
  * A quote that occurs more than once in the cited version is **ambiguous**: all occurrences are used
    (occurrences never overlap each other) and the case is reported per tier.
  * A quote that spans several chunks (the quote can cover more than two when chunks overlap) marks
    every chunk that fully contains it **or overlaps at least 30% of its characters** as relevant.
    Sensitivity check: the same metrics with full containment only.
  * A quote that cannot be found is **unmatched**: it yields no label, and is reported by question and
    reason.
* **Evaluable questions:** a question is evaluable only if it has at least one label. The report lists
  how many questions are evaluable and every exclusion with its reason (unanswerable, no citations,
  change-feed version absent, all quotes unmatched). **A missing label is never a retrieval success**
  and is never counted in a numerator or silently dropped. Partially matched questions are flagged.
* Gold (answers, citations, quotes, notes) and labels stay local and are used only to score.

## 5. Method

1. Chunk the pool once and fingerprint it; generate labels locally.
2. **Development stage:** embed all chunks and the **evaluable** development question strings (those
   with at least one relevance label; unanswerable and unlabelled questions are never sent) for each
   of the two paid runs, plus the derivation validation sample. Cache vectors and token usage under ignored
   `artifacts/embedding_eval/` using the identity in section 9.
3. Derive and normalise the 1024-dimension vectors (A, B) and run the validation (section 2).
4. Retrieve by exact brute-force cosine similarity in NumPy over the whole pool (no Pinecone, LightRAG,
   approximate search, filter or temporal eligibility), top 20 per question, fixed tie-breaks
   (similarity, then chunk id).
5. Score on development and apply the decision rule (section 6). Freeze the selection and configuration.
6. **Confirmation stage (separate approval of its small cost):** embed the held-out question strings
   only, score once, and report. Write the manifest and report under
   `artifacts/embedding_eval/<run id>/`.

## 6. Metrics and decision rule (fixed before running)

* **Primary:** Recall@10 at chunk level (share of evaluable questions with at least one relevant chunk
  in the top 10).
* **Secondary:** MRR@20, nDCG@10 and **document-version confusion** (share of top-10 chunks from other
  versions of a cited document). Supporting: Recall@1, @5, @20, document and version hit@10, and "all
  cited chunks found" @10. Operational: vectors, bytes per vector, tokens and cost.
* **Uncertainty:** seeded paired bootstrap over questions (1,000 resamples) for each Recall@10 and for
  paired differences, reported with n.
* **Thresholds (provisional):** meaningful improvement = **+3 percentage points** of Recall@10;
  acceptable loss margin = **2 percentage points**.
* **Large versus small at 1024 (A against B), development split, Δ = B − A:**
  * B is meaningfully better if Δ ≥ +3 and the 95% interval excludes zero: choose B.
  * B is acceptably close if the interval's **lower bound is ≥ −2**: choose the cheaper B (evidence
    that its loss is within the margin; no automatic preference for the larger model).
  * A is meaningfully better if Δ ≤ −2 and the interval's upper bound is < 0: choose A.
  * Otherwise the comparison is **inconclusive**: report it, and decide with you; do not default to A.
* **Dimension cost (C against A, and D against B):** report both. If the point estimate of the
  loss is ≥ 2 points with an interval excluding zero, it is a **meaningful loss**; if the interval's
  upper bound is < 2 the loss is acceptable; anything else is inconclusive. Meaningful **and**
  inconclusive losses are escalated to you before the physical index is finalised.
* **Weak retrieval:** if every candidate's Recall@20 is below 0.85, report that embeddings alone are
  not enough and that hybrid and graph retrieval and lineage carry the weight.
* **Held-out confirmation:** score the chosen configuration once. A held-out Recall@10 more than 10
  points below development is an **investigation trigger**, not the sole criterion; report both
  results with their intervals and what was investigated. No tuning on held-out data.
* **Gates for this evaluation type:** identical chunks and queries for all candidates, exact local
  scoring, no gold or labels sent to the provider, validated 1024 derivation, cost within budget.
* The outcome is a recommendation for approval; the index tag changes only after your approval.

## 7. Cost estimate and maximum budget (OpenAI list prices; confirm on the pricing page)

| Item | Tokens (estimate) | Price per 1 M | Cost |
|:--|:--|:--|:--|
| Chunks, `text-embedding-3-large` | about 1.15 M (with overlap) | $0.13 | about $0.15 |
| Chunks, `text-embedding-3-small` | about 1.15 M | $0.02 | about $0.02 |
| Development question strings, both models | about 5 k | | under $0.01 |
| Held-out confirmation question strings, both models | about 2 k | | under $0.01 |
| Derivation validation samples (20 texts per model) | under 0.1 M | | under $0.01 |
| **Preliminary estimate** | | | **about $0.20** |

**Measured by the offline dry run** (development split, three-tier labels, 2026-12-09; token counts
are still estimates of one token per four characters): 3,882 distinct chunk texts (3,956 chunks)
of about 1,052,593 tokens per model; 70 evaluable development questions (1,743 tokens); a
20-text validation sample (5,679 tokens). Nominal cost: large $0.1378, small $0.0212, development
total **$0.1590**; held-out confirmation upper bound (all 34 held-out question strings, large model)
$0.0001. Worst case with two retries: development $0.4772 and confirmation $0.0004, **$0.4774**
in total, within the $1.00 cap.

**Requests, batches and retries.** A *request group* is one (stage, model) set of texts: six in the
development stage (chunks, questions and validation for each of the two models) and one for
confirmation. Each group is sent in batches of at most 100 texts and every batch is one API
request: 39 + 1 + 1 = 41 per model, **82 in development**, plus **1** for confirmation, **83 API
requests** if nothing fails. A batch may be attempted `1 + POLICYPILOT_MAX_RETRIES` times, so the
worst case is 83 x 3 = **249 attempts**, all priced in the worst-case figure above.

**Proposed maximum: $1.00** (`POLICYPILOT_MAX_RUN_COST_USD`), including validation calls, held-out
confirmation and bounded retries (with at most `POLICYPILOT_MAX_RETRIES=2`, a worst case in which
every batch is repeated stays near $0.60). Neither figure authorises spending. A local dry run counts
characters and tokens first with no API call. The tool aborts if the estimate or the running total
would exceed the cap or the budget cannot be checked, records the token counts the API reports, and
sets request timeouts. The cap is enforced by the tool, not by the provider.

## 8. Data egress (requires explicit approval)

* **Provider documentation (to be re-read at approval time):** OpenAI documents no default training
  use of API data, up to 30 days of abuse-monitoring retention, no application-state retention for
  `/v1/embeddings`, and Zero Data Retention eligibility (embeddings guide and "your data" guide).
* **Before requesting approval:** the actual API project's data-sharing and retention configuration is
  verified from the account (you check the project settings; I make no API call to do so) and
  recorded here.
* **Sent to OpenAI:** chunk texts of the baseline pool (fictional Harborline documents), the
  evaluable development question strings, the 40 validation texts (a subset of the chunks), and, at
  the confirmation stage only, the evaluable held-out question strings. Counts and categories are logged, never
  content.
* **Never sent:** reference answers, expected citations and quotes, `reg_refs`, notes, `qtype`,
  `requires`, derived relevance labels or split membership; case database rows or any customer PII;
  credentials; the 7 `recognized_only` OCR texts; the emails; any excluded content.
* **Local only:** vectors, labels, manifests and reports stay under ignored `artifacts/`; nothing is
  committed.

## 9. Reproducibility and cache isolation

* **Embedding cache identity:** provider, model identity as returned, requested and returned
  dimension, SHA-256 of the exact input text, encoding format and the other request parameters, plus
  the derivation (native, or first 1024 values with L2 normalisation, with its code version). Any
  change is a miss. Native 3072 and 1536 vectors, derived 1024 vectors and API 1024 validation vectors
  are stored separately and never mixed; the cache is separate from any production artifact.
* **Run manifest (immutable):** git commit and dirty flag, configuration hash, chunker version and chunk
  set hash, dataset and split hashes, label-generation version and counts, candidates, seeds, library
  versions, command, tokens and cost.
* Brute-force NumPy retrieval with fixed tie-breaks is deterministic for identical vectors. Provider
  embeddings can vary between calls; the cache fixes the vectors used and the validation sample
  records the observed difference.

## 10. Execution steps (each requires approval; none done)

1. Implement the offline infrastructure (separate implementation plan), test-first with a fake
   embedding client.
2. Local dry run on the real corpus (no API) and a report of pool, chunk, label and exclusion counts.
3. Availability check: retrieve the two model ids and confirm `dimensions=1024` on one tiny input.
4. Verify the API project's retention settings; approve the egress and the maximum budget for the
   development stage; set `OPENAI_API_KEY` locally (never printed).
5. Development-stage paid run, validation, decision rule, freeze.
6. Separately approved confirmation stage, report and recorded decision in
   `docs/DEVELOPMENT_STATUS.md`.

## 11. Limitations

* The frozen split is 83 development and 34 held-out questions; 70 development questions are
  evaluable (the held-out share is measured only at confirmation). Small samples give wide intervals; many comparisons will be
  inconclusive, and the hidden evaluation set may differ from the public one.
* Chunking is provisional and may differ from the production chunker.
* Embedding-only retrieval ignores LightRAG's keyword, entity and graph retrieval and the temporal
  eligibility filter; only the comparison between candidates is meaningful.
* Labels exist only where a quote is found in the baseline text; later release changes are not covered.
* On the real development split the labels cover 70 of 78 answerable questions: 51 with exact or
  whitespace matches and 19 more only through the markup tier; one question is excluded because a
  quote differs from the text beyond formatting (`CPS-SOP-` versus a `###` placeholder) and one
  citation stays unmatched because a hyphen before a digit may be a minus sign. Markup-tier matches
  are therefore a reported, separable subset.
* **Pending Task 11 investigation:** gold quotes carry formatting syntax (Markdown emphasis, tables,
  lists) that the canonical text produced by the current parsers does not preserve. The submission
  requires quotes to occur verbatim in the cited version, so the canonical-text and citation
  validation design must decide how formatting is kept or normalised. Nothing was changed for this
  evaluation.
* The evaluation does not assess answers, citations or refusals, and uses no AI judge.

## 12. Requirements for the subsequent paid evaluation (approved 2026-12-09)

These are binding requirements for the paid evaluation. Items 1 and 3 are **not yet implemented**;
they are implementation work for the step that builds the real provider client.

1. **Fully matched-only sensitivity analysis.** Besides the main results, report every retrieval
   metric for the questions whose citations were all matched (excluding partially labelled
   questions), alongside the exact-only and exact-plus-whitespace coverage already reported.
2. **Absolute versus comparative claims.** The held-out confirmation supports an absolute
   statement about the selected configuration's performance. It does not show that one model is
   better than another, because the held-out stage scores only the selected candidate. Comparative
   superiority rests on the development split and its paired intervals, and the report must say so.
3. **Lost or invalid cache.** If the embedding cache is lost or invalid, stop before any
   re-embedding and request separate approval with a fresh estimate. A confirmation stage must never
   re-embed the corpus silently (the offline code currently prices such a case in its preflight and
   would proceed within budget; that behaviour must be replaced by a stop).
4. **Task 11.** The production formatting-preservation investigation (gold quotes carry formatting
   that the canonical text drops) stays pending under Task 11.

## 13. Real OpenAI client infrastructure (implemented offline; nothing has been sent)

* **SDK:** `openai==3.59.0` (PyPI, released 2026-11-24, `py3-none-any` wheel, Python >= 3.10 with
  3.13 listed, not yanked); its transport is `httpx2` 2.18.0, which the project already locked as a
  development dependency. The only lock additions are `openai` and `jiter` 0.19.0. The SDK is
  imported in one module (`openai_client.py`).
* **No hidden retries:** `max_retries=0`, an explicit `httpx2` client with `retries=0`,
  `follow_redirects=False` and `trust_env=False`, a fixed approved `base_url` that no environment
  variable can change, and a request hook that refuses any other scheme, host or path. One executor
  attempt is exactly one HTTP request, and the executor is the only retrier. `Retry-After` is
  honoured up to the allowed limit; a longer wait stops the run.
* **Budget:** a durable, hash-chained, `fsync`-ed spend ledger records every attempt before it is
  sent and is cumulative across the availability check, development, confirmation and resumed runs
  (one ledger per experiment identity, lock-protected, fail-closed). Billed usage is recorded even
  for an unusable response; unknown usage keeps the conservative reservation. The first batch of
  each model is reserved at 1.5x and stops the run if the token estimate was more than 1.3x too low.
* **Cache:** a run journal and cache manifest bound to the same experiment identity enforce the
  cache-loss stop: missing or invalid completed vectors stop the run before any request, with no
  automatic re-embedding; confirmation never re-embeds the corpus.
* **Egress:** stage-specific allowlists of approved provenance and content hashes (eligible chunks,
  the stage's own evaluable questions, the validation sample, or synthetic strings), not a scan for
  gold values.
* **Gate:** a paid call needs `--execute`, an approval file whose fields match the recomputed plan
  exactly (endpoint, models, dimensions, configuration, prices, dataset, split, payload hash, stage,
  budgets, expiry, retention and price verification dates, tokenizer), and the gate variable
  `EMBEDDING_EVAL_PAID_GATE` set to the approval's `approval_id` (it avoids the `POLICYPILOT_`
  prefix because the strict settings loader rejects unknown names with that prefix). Every
  refusal happens before credentials are read or a client is built. The approval file is a local
  safeguard, not cryptographic proof of authorisation. **Development and confirmation cannot pass
  the gate until exact local token counting exists** (below).
* **Availability check (run 2026-12-09, accepted):** 2 model lookups and 4 embedding requests on 3
  synthetic strings (23 exact tokens per request); actual cost $0.0000069 against a $0.01 stage cap
  within the $1.00 cumulative cap. Both models returned the expected native dimensions (3072 and
  1536), and derived 1024-dimension vectors matched the API's to cosine 0.9999994.
* **Sensitivity:** every report also gives metrics on fully matched questions and on exact-only and
  exact-plus-whitespace labels; confirmation gives fully matched metrics for the selected candidate
  and states that it supports an absolute claim only.
* **Pending exact token counting (separate approval):** download `cl100k_base.tiktoken` once from
  `https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken`, accept it only if its
  SHA-256 is `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7`, store it in a
  dedicated `TIKTOKEN_CACHE_DIR`, count tokens locally (no network) and record the vocabulary hash
  in the approval. Character-based estimates are not sufficient for strict budget enforcement.
