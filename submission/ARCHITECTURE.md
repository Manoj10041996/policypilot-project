# PolicyPilot architecture

An assistant for disputes analysts at the fictional Harborline Bank: it answers from policy
documents, regulations and the case database, for a stated date, with exact quotes, and refuses
when the evidence is missing. It is a course project, not an authorised banking deployment.

One Python application (modular monolith), four paths: ingestion, question answering, change
processing and evaluation. The approved design diagram is `docs/policy-pilot-final.drawio.html`;
this page describes what is **built**.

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
  subgraph Ask
    Q[Question] --> PLAN[Rules-based planner]
    PLAN -->|case number| SQL[Read-only case database] --> DL[Deadline calculator]
    PLAN -->|facts in the question| DL
    PLAN -->|regulation section| REG[Dated local regulations]
    PLAN -->|otherwise| RET[Vector search plus graph links] --> ELIG[As-of eligibility filter]
    ELIG --> SEL[Model selects passage ids] --> VAL[Validate, settle conflicts, quote]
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

## Indexing: a hybrid, chosen on measured cost and hardware

The first design had a paid model extract entities from every chunk. A 24-version pilot cost
$2.98, about $0.0126 a chunk and 98% of it chat calls, which put the full corpus near $37. It was
replaced by:

- **Embeddings:** `stella_en_400M_v5` at a pinned revision, run locally (1024 dimensions, its own
  Pinecone index, so models are never mixed).
- **Graph built by code, every version:** documents, versions, headings, owners, source systems,
  document IDs literally named in text, and lineage and regulation links re-checked against the
  text (56 lineage, 450 regulation).
- **Model extraction only for bulletins, memos, policies and procedures** (up to 900 chunks),
  with `qwen3.5:4b` on a 6 GB laptop GPU.

Local model benchmark on two (9B) and three (4B) chunks against the paid model's output (a tiny
sample, not a quality claim): `qwen3.5:9b` did not fit the GPU (55%), 11 tokens/s; `qwen3.5:4b` fitted, 54
tokens/s, about 32 s a chunk, entity overlap 0.61, **relation overlap 0.16**, every extracted name
present in the text. On committee minutes its relation lines drop a field and are rejected.
Full extraction with it would take about 26 hours, hence the hybrid.

What was actually built: all 329 indexable versions (2,927 chunks) are embedded and searchable.
Model extraction was stopped for lack of memory on the laptop after **30 versions (158 chunks)**;
the rest are indexed for search only. The code-built graph covers every version.

The graph only finds evidence. Linked versions' chunks get up to three places beside the vector
results and pass the same date filter; nothing stored in the graph reaches the answer model.

## Versions and dates

- Identity is `(doc_id, version)`, never a file path. SHA-256 identifies content only.
- Two independent clocks: the **checkpoint** (how much history is known: baseline, or after release
  N) and **as_of** (when the rules must apply). Validity is half open, `[from, until)`.
- A version reaches the model only if it is eligible on `as_of` at that checkpoint. Unknown,
  blocked or colliding versions fail closed. A version resting on one source is marked provisional
  in the answer.
- Explicit `as_of` wins; a case question otherwise uses the case's notice date; anything else
  uses today.
- Baseline lifecycle result: 98 versions confirmed, 211 provisional, 27 unresolved, 2 blocked.

## Answers and safety

- The passage selector is either the paid chat model or a local 4B with a 16,384-token context
  (`POLICYPILOT_SELECTOR`); both get the same prompt and the same contract.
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
- The case database is opened read only with an authorizer, allowed schema, row and time limits;
  customer and staff personal fields have no place in the result types.
- Paid calls need an explicit budget; each request reserves its worst case before it is sent.
  Full-corpus and release indexing also need an approval bound to a plan hash.

## Graph schema

LightRAG's: one Neo4j label per workspace; nodes are extracted entities (`entity_id`,
`entity_type`, `description`, `source_id` listing supporting chunks); relationships carry
`description`, `keywords`, `weight` and `source_id`. Graph text is never shown to the answer model.

The graph the agent reads is the code-built one beside it: `PPVersion`, `PPDocument`, section,
owner and system nodes per workspace, with `HAS_VERSION`, `HAS_SECTION`, `OWNED_BY`,
`FROM_SYSTEM`, `REFERENCES`, `CITES_REGULATION`, `REPLACES` and `SUPERSEDES` edges. LightRAG's
extracted entities are stored but not used to answer.

## API and deployment

`docker compose up -d --build --wait backend` starts Neo4j and the API (loopback, read-only
filesystem, non-root, reference data mounted read only). Pinecone and the model provider are
external. **There is no authentication or authorisation**: it must stay on loopback. A real
deployment would need authenticated users, per-role access to case data, TLS and rate limits.

## Tried and dropped, or restricted

- PyMuPDF was replaced by pdfplumber for text PDFs.
- OCR of the 7 scanned PDFs missed its accuracy targets; its text may only help locate evidence.
- Embedding comparison (development split): large and small models were within noise; 3-large at
  1024 dimensions was kept as an engineering choice, not a measured win. Held-out Recall@10 0.667
  (n = 30, 95% interval 0.50 to 0.83), embeddings only.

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
- Counting or summing across cases is not supported.
- The planner is rules based; unusual phrasing can take the document route.
