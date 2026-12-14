# PolicyPilot architecture

The approved design diagram is `docs/policy-pilot-final.drawio.html`; this page describes what is
**built**, and lists what is not under "Known gaps". PolicyPilot is a course project about a
fictional bank, not an authorised banking deployment.

## The problem

Harborline Bank is a mid-sized US bank. Its disputes analysts handle claims such as "I never made
this purchase" or "I was charged twice", and every claim runs on a legal clock:

- **Regulation E** (debit, ATM, electronic transfers): investigate within 10 business days, or take
  up to 45 days (90 in some cases) if provisional credit is given within those 10. New accounts
  get longer periods. Results go to the customer within 3 business days.
- **Regulation Z** (credit cards): the customer reports within 60 days of the statement, the bank
  acknowledges within 30 days and resolves within 2 billing cycles (at most 90 days).

The bank's own policy, procedures, job aids, wiki, memos, bulletins, minutes and emails sit on top
of the law. The answer to one question can be spread over several of them, in several versions, and
they can disagree. The hard part is not finding text but finding the version and rule **in force on
the relevant date**.

The supplied corpus is 364 files (DOCX, PDF, HTML, email, XLSX, PPTX) from five systems: a policy
portal, SharePoint, the OpsWiki (Confluence), a shared drive and an email archive.

## Users and scope

Users are disputes analysts and compliance officers. In scope:

- document ingestion, indexing and incremental change releases;
- answers for today or for a past date, with document ID, version and exact quote;
- conflict handling between sources, and links to Reg E and Reg Z text;
- deadline calculation, and read-only questions about one dispute case.

Out of scope: deciding cases, posting or reversing credits, and changing any record.

## Requirements

**Functional:** ingest all five sources; keep every version with its lifecycle; answer with the
applicable version; explain a conflict or refuse; calculate deadlines in code; query the case
database; apply releases without rebuilding everything; offer a command line and an API.

**Non-functional:**

| Quality | How it is met |
|:--|:--|
| Temporal correctness | Versions not in force on the date are removed before the model sees anything |
| Traceability | Quotes are copied by code from stored text, with document ID and version |
| Fail closed | Missing, unverified or unresolved evidence leads to a refusal |
| Security and privacy | Case database read only; personal fields are not in result types; API on loopback |
| Bounded work | By default 8 agent steps, 2 retries, 60 s per request |
| Cost control | Paid calls need an explicit budget, reserved before each request |
| Reproducibility | Locked dependencies, pinned models and containers, a manifest for each evaluation run |
| Untrusted content | Document text is data: it never chooses a tool, and instruction-like passages are withheld |
| Observability | Structured JSON application logs |

No availability or latency target has been set.

## Overview

One Python application (modular monolith) with four paths: ingestion, question answering, change
processing and evaluation.

```mermaid
flowchart LR
  subgraph Ingest
    C[Corpus files] --> P[Parsers and restricted OCR] --> CAT[(SQLite version catalog)]
    CAT --> CH[Structure-aware chunks] --> LR[LightRAG]
    LR -->|Stella, local| PC[(Pinecone: chunk and entity vectors)]
    LR -->|local model, chosen families| NEO[(Neo4j: extracted entities)]
    CAT -->|code only| KG[(Neo4j: versions, lineage, references)]
  end
  REL[Change releases] --> ST[(Release states)]
  CAT --> ST
  U[Analyst: API or command line] --> Q
  subgraph Ask
    Q[Question] --> PLAN[Rules-based planner]
    PLAN -->|case number| SQL[Read-only case database] --> DL[Deadline calculator]
    PLAN -->|facts in the question| DL
    PLAN -->|regulation section| REG[Dated local regulations]
    PLAN -->|otherwise| RET[Vector search plus graph links] --> ELIG[As-of eligibility filter]
    ELIG --> SEL[Model selects passage ids] --> VAL[Validate, settle conflicts, quote]
    VAL --> A[Answer with evidence, or refusal]
    DL --> A
    SQL --> A
  end
  PC --> RET
  KG --> RET
  CAT --> ELIG
  ST --> ELIG
```

## Components

| Path | What it does |
|:--|:--|
| `app/ingestion/` | Inventory and checksums, parsers (PDF, DOCX, HTML, email, XLSX, PPTX), restricted OCR, metadata reconciliation, version catalog, normalisation, chunking, resumable indexing |
| `app/lifecycle/` | Facts per version and checkpoint, eligibility for a date, release application |
| `app/storage/` | SQLite catalog, custom Pinecone `BaseVectorStorage` adapter for LightRAG, Neo4j setup |
| `app/retrieval/` | Canonical-text candidate resolution, as-of filtering with bounded over-fetch |
| `app/tools/` | Business-day calendar, deadline engine, guarded case SQL, regulation lookup |
| `app/agent/` | LangGraph workflow: plan, gather, select, validate, answer |
| `app/generation/` | Deterministic answer text, citations and refusals |
| `app/api/`, `scripts/` | FastAPI (`/ask`, `/health`, `/health/ready`) and command line |
| `app/evaluation/` | Runner, scorer, submission validator; production code never imports it |

## Workflow 1: initial ingestion

1. **Inventory** the files and compare the SHA-256 of their original bytes with the supplied
   checksums.
2. **Parse** each format, keeping headings, tables and source locations. The 7 image-only PDFs are
   read with Tesseract in a container with no network.
3. **Reconcile metadata** between each document and the registry, which is not always right.
   Disagreements are recorded, not silently resolved.
4. **Catalog** every `(doc_id, version)` with its canonical text in SQLite.
5. **Derive lifecycle facts**: when each version starts and stops being in force.
6. **Chunk and embed** into Pinecone (1,500 characters, 150 overlap). Indexing can be resumed.
7. **Build the graph** in Neo4j.

## Workflow 2: answering a question

1. **Plan.** Fixed rules, not a model, choose the route from the question alone: refuse, case
   facts, deadline for a case, calculation from stated facts, regulation section, or documents.
2. **Fix the date.** An explicit `as_of` wins; a case question otherwise uses the case's notice
   date; anything else uses today.
3. **Gather evidence** with the route's tool or with retrieval, and drop whatever is not eligible
   on that date. Case and deadline answers involve no model.
4. **Select.** For regulation and document routes a model returns the ids of the offered passages
   that answer the question.
5. **Validate.** Code checks that the passages concern what was asked, looks for disagreements and
   settles those it can.
6. **Answer or refuse.** Code writes the answer and copies the quotes and citations.

LangGraph runs these steps; the only loop retries an unusable model reply.

## Workflow 3: incremental releases

1. Check every path and payload SHA-256, then apply events in folder and line order.
2. **UPSERT** adds a version and keeps the earlier ones; a future-effective rule waits for its date.
   **RETIRE** ends a version's validity but keeps its text for earlier dates. **DELETE** removes
   evidence.
3. Each release produces a new state; the baseline catalog is only read.
4. Index only what changed, then write that release's graph edges.

`changes_applied.md` records what was done for each event.

## Versions and dates

Two parts carry this: the **lifecycle manager** (`app/lifecycle/`) records when each version starts
and stops being in force, and the **eligibility filter** applies those facts to the date asked
about, before retrieval results reach the model.

- Identity is `(doc_id, version)`, never a file path. SHA-256 identifies content only.
- A version can be in force, not yet effective, superseded, retired, expired or deleted.
- Two independent clocks: the **checkpoint** (how much history is known: baseline, or after release
  N) and **as_of** (when the rules must apply). Validity is half open, `[from, until)`.
- A version reaches the model only if it is eligible on `as_of` at that checkpoint. Unknown,
  blocked or colliding versions fail closed. A version resting on one source is marked provisional
  in the answer.
- Baseline lifecycle result: 98 versions confirmed, 211 provisional, 27 unresolved, 2 blocked.

## Indexing: vector search and a graph, chosen on measured cost and hardware

Plain (naive) RAG embeds the question and returns the most similar chunks. LightRAG also extracts
entities and relationships into a graph, which can connect information for multi-step questions, at
the price of slower and costlier ingestion, more storage and harder maintenance.

The first design had a paid model extract entities from every chunk. A 24-version pilot cost
$2.98, about $0.0126 a chunk and 98% of it chat calls, which put the full corpus near $37. It was
replaced by a hybrid:

- **Embeddings:** `stella_en_400M_v5` at a pinned revision, run locally (1024 dimensions, its own
  Pinecone index, so models are never mixed).
- **Graph built by code, every version:** documents, versions, headings, owners, source systems,
  document IDs literally named in text, and lineage and regulation links re-checked against the
  text (56 lineage, 450 regulation).
- **Model extraction only for bulletins, memos, policies and procedures** (up to 900 chunks),
  with `qwen3.5:4b` on a 6 GB laptop GPU.

Local model benchmark on two (9B) and three (4B) chunks against the paid model's output (a tiny
sample, not a quality claim): `qwen3.5:9b` did not fit the GPU (55%), 11 tokens/s; `qwen3.5:4b`
fitted, 54 tokens/s, about 32 s a chunk, entity recall 0.61, **relation recall 0.16**, every
extracted name present in the text. On committee minutes its relation lines drop a field and are
rejected. Full extraction with it would take about 26 hours, hence the hybrid.

What was actually built: all 329 indexable versions (2,927 chunks) are embedded and searchable.
Model extraction was stopped for lack of memory on the laptop after **30 versions (158 chunks)**;
the rest are indexed for search only. The code-built graph covers every version.

The graph only finds evidence. Linked versions' chunks get up to three places beside the vector
results and pass the same date filter; nothing stored in the graph reaches the answer model. On 59
development questions it found an expected version for one more question and no extra expected
quote (`EVAL_REPORT.md`).

## Answers and safety

- The passage selector is a local 4B model with a 16,384-token context (chosen for the full
  corpus) or the paid chat model (`POLICYPILOT_SELECTOR`); both get the same prompt and contract.
- The model only returns ids of offered passages. Code copies the quotes, so a quote cannot be
  invented; a passage that looks like an instruction is withheld from the model.
- When passages state different periods for one duty, the design's conflict order applies: a
  rule for another product is set aside; different products, or an exception beside a general
  rule, are both shown; then recorded supersession; then authority (policy > standard >
  procedure > job aid > wiki/FAQ/email, with a document's tier classified provisionally from its
  ID). Anything else is refused with both quotes. Recency is never used.
- A yes or no is given only as far as the dates prove it: a business-day step done within as many
  calendar days is on time under any calendar; otherwise the bank-calendar result is reported as
  not conclusive.
- Deadlines are computed by code from case facts or facts stated in the question, with periods
  read from the verified regulation text in force on the date. Business days follow the bank's
  procedure calendar (Federal Reserve holidays); because that is not verified as the institution's
  operating calendar under 12 CFR 1005.2(d), compliance on it is reported as a bank-calendar result.
- Live eCFR and Federal Register lookups are off unless enabled; local versioned text comes first.
- The case database is opened read only with an authorizer, allowed schema, row and time limits;
  queries are fixed in code, never written by a model, and customer and staff personal fields have
  no place in the result types.
- Paid calls need an explicit budget; each request reserves its worst case before it is sent.
  Full-corpus and release indexing also need an approval bound to a plan hash.

## Storage and graph schema

| Store | Holds |
|:--|:--|
| SQLite version catalog | Versions, provenance, path history, canonical text |
| Pinecone | Chunk and entity vectors |
| Neo4j | The code-built graph and LightRAG's extracted entities |
| Supplied SQLite case database | Customers, transactions, cases; only read |

The graph the agent reads is built by code: `PPVersion`, `PPDocument`, section, owner and system
nodes per workspace, with `HAS_VERSION`, `HAS_SECTION`, `OWNED_BY`, `FROM_SYSTEM`, `REFERENCES`,
`CITES_REGULATION`, `REPLACES` and `SUPERSEDES` edges.

Beside it is LightRAG's own schema: one Neo4j label per workspace; nodes are extracted entities
(`entity_id`, `entity_type`, `description`, `source_id` listing supporting chunks); relationships
carry `description`, `keywords`, `weight` and `source_id`. These are stored but not used to answer,
and graph text is never shown to the answer model.

## Technology stack

| Layer | Choice |
|:--|:--|
| Language and API | Python 3.13, uv, FastAPI, Uvicorn, Pydantic |
| Orchestration | LangGraph |
| Models | Local: Stella embeddings, `qwen3.5:4b`. Paid, optional: OpenAI |
| Parsing | pdfplumber, python-docx, BeautifulSoup4, stdlib `email`, openpyxl, python-pptx, Tesseract |
| Retrieval and storage | LightRAG, Pinecone, Neo4j (Docker), SQLite |
| Quality | pytest, Ruff, mypy, Docker Compose, GitHub Actions |

## API and deployment

`docker compose up -d --build --wait backend` starts Neo4j and the API (loopback, read-only
filesystem, non-root, reference data mounted read only). Pinecone and the model provider are
external. **There is no authentication or authorisation**: it must stay on loopback. A real
deployment would need authenticated users, per-role access to case data, TLS and rate limits.

## Evaluation

`scripts.run_evaluation` runs the 117 public questions at the baseline and after each release.
Reference answers are read only by `app/evaluation/`. Configuration choices use a frozen
development split; held-out questions are kept apart. Code checks refusals, dates, quotes and
references, but cannot judge whether a free-text answer is right. Results are in `EVAL_REPORT.md`.

## Tried and dropped, or restricted

- PyMuPDF was replaced by pdfplumber for text PDFs.
- OCR of the 7 scanned PDFs missed its accuracy targets; its text may only help locate evidence.
- Paid entity extraction for every chunk was dropped on cost (see "Indexing").
- A first embedding comparison kept OpenAI 3-large at 1024 dimensions as an engineering choice,
  not a measured win (the large and small models were within noise). The full corpus then moved to
  local Stella, which showed no measurable difference from 3-large (`EVAL_REPORT.md`).

## Known gaps

- By default document answers still come from the two-version `CPS-SOP-211` sample; the full
  index is chosen with `POLICYPILOT_DOCUMENT_INDEX`.
- Entity extraction covers 30 of 329 versions, and on development questions the graph added
  little to retrieval (`EVAL_REPORT.md`).
- The index is reopened for every document question, and the first one after a start also loads
  the embedding model and derives the corpus facts (about 50 s in the CPU-only container).
- Releases 1 to 3 are applied and indexed in `corpuslocal`; release content has no
  model-extracted entities.
- Authority tiers come from a document-ID prefix table; memos, minutes and reports are
  unclassified and settle nothing. Wording that claims to override another document is not yet
  read, and the baseline records no cross-document supersession.
- Some answerable questions are refused, and some near-miss passages are accepted. Answer
  correctness has not been measured.
- 9 of 338 versions are not indexed: 2 blocked by an identity collision, 7 with no quotable text.
- Dates are tracked per document version; a rule inside a document with its own effective date is
  not tracked separately.
- The graph has no deadline or role nodes; the only role-like link is a version's owner.
- Of the real public data, only the regulation text and the holiday calendar are used; CFPB
  guidance, enforcement orders, complaints and Federal Register files are not indexed.
- There is no web page in this submission; a desktop interface is being developed separately.
- Counting or summing across cases is not supported.
- The planner is rules based; unusual phrasing can take the document route.
