# PolicyPilot — Evaluation Rules

## 1. Scope and prerequisites

- Apply to every evaluation: retrieval and embedding comparisons, answer and citation scoring,
  official checkpoint and release-regression runs, any AI judging, and the submission report.
- Before planning, read `CLAUDE.md` (sections 5, 8, 9, 10), `p1-policypilot/docs/SUBMISSION.md`,
  `p1-policypilot/docs/DATA_GUIDE.md` section 6, `.claude/rules/ingestion.md` and
  `docs/DEVELOPMENT_STATUS.md`. Follow the official grading weights and prediction schema; these rules
  never change them.
- Evaluation code lives in `app/evaluation/` (runner, scoring, reporting) and
  `scripts/run_evaluation.py`. Keep it separate from the production execution path: production code
  (API, agent, retrieval, generation, ingestion) must not import `app.evaluation`, and evaluation
  modules must not be required to answer a question. Write scorers test-first on synthetic fixtures.
- Register the dataset, split, metrics, decision rule, budget and data egress before running anything.
  Implement one approved evaluation increment at a time.

## 2. Leakage prevention

- Gold values are reference answers, expected citations, expected `reg_refs`, and the labels `qtype`,
  `difficulty`, `requires` and `notes`, plus anything derived from them (for example relevance labels).
  They are used only for scoring and selection.
- Field names such as `answer`, `citations` and `reg_refs` are legitimate schema fields of predictions
  and may appear in production code. The rule protects gold values, not names.
- Legitimate: during an evaluation run, passing each question's `question` and `as_of` to the
  application exactly as a user would, and recording the application's output. Forbidden: hardcoding
  question IDs, question text or answers; branching on `qtype`, `requires` or an ID; indexing public
  questions or their gold; using them as few-shot or prompt examples; or letting gold reach any
  application input, model context, index, graph, cache or log.
- The application receives only `question`, `as_of` and an opaque request id. Only `app/evaluation/`
  reads `eval/` files, and it reads them only to score or to feed that input.
- Static tests scan production code (everything outside `app/evaluation/`) for reads of `eval/`,
  public question IDs and gold strings, and for `app.evaluation` imports.
- Never rewrite gold. Derived labels are generated artifacts under `artifacts/` with provenance and
  the gold hash they came from; they are never indexed or sent to a provider.
- Raw evaluation artifacts (run outputs, caches, labels, per-question results) live under ignored
  `artifacts/`. The required submission files (`submission/predictions.jsonl`, `ARCHITECTURE.md`,
  `EVAL_REPORT.md`, `changes_applied.md`) are written at their official locations and quote gold only
  as needed for failure analysis.

## 3. Deterministic and AI-based evaluation

- Code decides what code can: schema validity, quote found verbatim in the cited version,
  `(doc_id, version)` match, `refused`, `as_of`, dates and business days, SQL-derived values, amounts,
  `reg_refs`, and retrieval metrics against derived labels. No LLM for these.
- Initially use deterministic scoring plus human review for free-text correctness. Do not send gold to
  an AI judge unless the user separately approves an explicit exception that stays consistent with
  `CLAUDE.md` section 8. An approved judge must be pinned (model, prompt version), use validated
  structured output and low-variance settings, run in an isolated call, be calibrated against a
  human-reviewed sample with agreement reported, and never override a failed deterministic check.
- Refusal quality is scored separately: correct refusal on unanswerable questions, wrong refusal on
  answerable ones.
- Apply gates according to evaluation type. Gates on final answers or citations (citation validity,
  verbatim quotes, refusal behaviour) apply to answer evaluations only. Retrieval and embedding
  comparisons produce no answers or citations; they use retrieval gates (section 6).
- Focused development runs (`CLAUDE.md` section 10 commands) that call a model are paid evaluations
  and follow section 7.

## 4. Datasets and held-out data

- Official checkpoints (`baseline`, `release_1..3`) run all 117 public questions with each supplied
  `as_of`, no filters, as `CLAUDE.md` requires. They are reporting runs: nothing is tuned from their
  per-question results, and held-out questions inside them keep the held-out rules below.
- Development and held-out split: deterministic, frozen, 70/30, stratified by `qtype` (at least one
  held-out question per type where the type has two or more). Before any tuning, register in
  `app/evaluation/splits/` a committed manifest holding only question IDs, the dataset SHA-256, the
  algorithm and the seed, with a test that recomputes it. Changing the split needs user approval and a
  note in `docs/DEVELOPMENT_STATUS.md`. The manifest never contains questions, answers or labels.
- Held-out data: never used for tuning, prompt edits, thresholds, scorer changes or failure diagnosis.
  Evaluate it after a code and configuration freeze, once per decision (model selection, final
  report); until the decision is recorded, look at aggregates only. If held-out examples are later
  used for development, disclose that they are no longer independent held-out data.
- Public questions are not a hidden-set proxy. Maintain independently authored synthetic probe cases
  (nothing copied from public questions or their gold) for temporal eligibility, conflicts, missing
  evidence, prompt injection and other edge cases, with their own expected results.
- Evaluate against the state that matches the checkpoint. `recognized_only` OCR text is not evidence
  (D57); questions that depend on it are reported as OCR-limited, never as passes.

## 5. Metrics and reproducibility

- Report by question type and overall, mirroring the grading: answers; citation quality (document,
  version, verbatim quote); dates, versions and changes (as_of, conflict, deadline, per-release
  correctness, regressions where a correct answer becomes wrong); refusal precision and recall;
  retrieval Recall@k, MRR, nDCG and document-version confusion; temporal-leakage count (must be 0).
- Always give n per slice. Give a seeded bootstrap confidence interval where n and the metric make it
  statistically meaningful; otherwise report counts and say that no interval is claimed. Never claim
  a difference inside the noise. Official weights appear only in a labelled estimated-grade view.
- Every run writes an immutable manifest under `artifacts/evaluation/<checkpoint>/<run id>/`: state and
  checkpoint, git commit and dirty flag, configuration hash, model identities, prompt versions,
  parameters, seeds, catalog and index identities, dataset and split hashes, command, usage and cost.
  Reuse only runs whose state and configuration match.
- Reproducibility: fixed ordering and tie-breaks, seeds recorded, results cached by identity. Do not
  claim that temperature 0 makes a provider deterministic; disclose provider and approximate-search
  nondeterminism and repeat close comparisons.
- Cache identities. Embeddings: provider, model identity, requested and returned dimension, input
  SHA-256, encoding format, any derivation (for example truncation) and the other request parameters.
  LLM calls: provider, model identity, prompt id and version, prompt hash, input hash and generation
  parameters. Changing any element is a cache miss; never mix identities in one cache entry.
- Before any provider call, validate that the state matches the checkpoint, the budget is checked, the
  dataset hash matches and no gold is in the inputs.

## 6. Model and configuration comparison

- Pre-register candidates, slice, metrics, minimum meaningful difference, decision rule and budget.
  Compare on the development split, paired on the same questions and state, changing one thing at a
  time, with a paired bootstrap for differences where meaningful.
- Select on the primary metric for that evaluation type, subject to its gates: for embeddings, same
  inputs and chunks, exact local scoring, no gold sent to the provider and cost within budget; for
  answer evaluations, zero temporal leakage and valid citations. A difference below the pre-registered
  minimum, or inside the interval, goes to the simpler, cheaper, more reversible option.
- Escalate irreversible constraints (for example the Pinecone index dimension) and losses beyond the
  stated margin to the user; never decide them silently.
- Confirm the winner once on held-out. If it does not hold, report both results.
- Availability checks and provider calls are separate approved steps. Record the decision, evidence
  and run ids in `docs/DEVELOPMENT_STATUS.md`; a candidate never changes a default by itself.

## 7. Budget and data egress

- Every paid evaluation needs separate user approval naming the models, the data sent, the maximum
  budget and the commands. There are no standing API budgets.
- Require an explicit positive `POLICYPILOT_MAX_RUN_COST_USD`, a local dry-run estimate first, abort
  when the cap would be exceeded or cannot be checked, and record actual provider usage. The tooling
  enforces the cap; never promise a provider-side limit. Retries are bounded.
- May leave the machine, only with approval: question strings, `as_of` and fictional corpus text
  chunks. Never: the case database or any customer PII, credentials, gold values or derived labels,
  and `recognized_only` OCR text unless approved. Log categories and counts sent, never content.
- Default tests make no paid, live or cloud calls; live evaluation tests are marked `live` and gated.

## 8. Honest reporting

- Report what ran (commands, run ids, dataset, split, n, cost) and what did not (skipped, blocked,
  failed, truncated) with reasons. Offline or fake-model results are labelled as such and never
  presented as system scores.
- Report every run of a checkpoint and every exclusion with its reason; no best-of-N. Keep failures
  (the submission analyses at least five, with root cause) and negative or inconclusive results.
- Never lower a target, weaken an assertion, change a scorer or edit gold to improve a number. A
  scorer change is versioned, re-run on all affected results and disclosed.
- State limitations: small n, split size, wide intervals, judge or reviewer limits, the hidden-set
  gap, OCR limits and provisional configurations.
- Take numbers from artifacts, never from memory. Update `submission/EVAL_REPORT.md` and
  `docs/DEVELOPMENT_STATUS.md` after verified runs; claim CI success only from an observed run.

## 9. Definition of done

- Scorer, split and budget-guard tests pass, leakage scans pass, `uv run python -m scripts.check`
  passes, the run manifest is written, the report lists limitations and the status document is
  updated. Stop for approval before any paid or live step, before commit, merge and push, and before
  the next task.
