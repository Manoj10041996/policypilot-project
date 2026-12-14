# PolicyPilot — evaluation report

## Status

| Part | State |
|---|---|
| Retrieval: local against OpenAI embeddings | Done, development questions |
| Retrieval: with and without graph evidence | Done, development questions |
| Passage selector: local against paid | Run; correctness awaits human review |
| Official checkpoints (`baseline`, `release_1` to `release_3`) | **Not yet run** |
| `predictions.jsonl` and five failure analyses | **Not yet produced** |

Nothing below is an official score. Every number comes from the development split (83 of the 117
public questions); the held-out questions were not used.

## What was measured against

- Index: workspace `corpuslocal`, Pinecone index `policypilot-stella` (1024 dimensions, cosine).
  All 329 indexable versions, 2,927 chunks (1,500 characters, 150 overlap). 9 versions are not
  indexed (2 blocked by an identity collision, 7 with no quotable text).
- Embeddings: `NovaSearch/stella_en_400M_v5`, revision `ffeb2b7`, run locally.
- Store check after indexing: manifest, LightRAG status, chunk text and Pinecone records agree
  for all 2,927 chunks, and every chunk occurs verbatim in its version's canonical text.
- Model extraction of entities covered only 30 versions (158 chunks) with a local 4B model; the
  other 299 are indexed for search only. The graph the agent uses is built by code from the
  catalog (versions, sections, owners, references, supersession) and covers all of them.

## Embeddings: local against OpenAI

Same chunks, same 70 evaluable development questions, exact cosine search. OpenAI
`text-embedding-3-large` was requested at 1,024 dimensions, not its full 3,072.

| Metric | OpenAI 3-large | Stella (local) |
|---|---|---|
| Recall@1 | 0.214 | 0.200 |
| Recall@5 | 0.514 | 0.557 |
| Recall@10 | 0.643 | 0.714 |
| Recall@20 | 0.729 | 0.757 |
| MRR@20 | 0.353 | 0.365 |
| nDCG@10 | 0.325 | 0.354 |
| Right document in the top 10 | 0.843 | 0.914 |
| Right version in the top 10 | 0.786 | 0.829 |
| Wrong version of the right document, top 10 (lower is better) | 0.076 | 0.090 |
| Median query embedding time | 225 ms | 22 ms |

Stella minus OpenAI, paired bootstrap, 1,000 resamples, 95% interval: Recall@10 +7.1 points
(-1.4 to +15.7); MRR@20 +1.2 points (-7.4 to +9.8). Both intervals include zero, so this shows no
difference, not that Stella is better. The rule fixed beforehand kept Stella unless its Recall@10
was more than 15 points worse. **Stella stays.**

## Graph evidence

59 development questions that take the document route, production retrieval path.

| Measure | Vector only | Vector and graph |
|---|---|---|
| An expected version is in the evidence | 52 | 53 |
| An expected quote is in the evidence | 32 | 32 |
| Mean chunks given to the selector | 5.9 | 8.6 |

The graph gained one question on versions and none on quotes, and lost none. On this measure its
benefit is marginal and it costs about 2.7 more chunks per question. It does not measure the
graph's other use, lineage rows fed to the precedence check.

## Passage selector: local against paid

10 development questions from the document and regulation routes, identical evidence for both.
Local: `qwen3.5:4b` (`policypilot-select`, 16k context). Paid: `gpt-6.1-terra`.

| Measure | Local | Paid |
|---|---|---|
| Answered / refused | 5 / 5 | 5 / 5 |
| Responses citing an expected version | 6 | 5 |
| Median selection time | 2.7 s | 1.7 s |
| Tokens in / out | not recorded | 46,283 / 151 |
| Cost | 0 | $0.047 |

- One local refusal (an unresolved conflict) carries citations, hence 6 cited against 5 answered.
- 8 of the 10 answers are identical. The choice turns on the other two.
- Request timeout was raised from 60 s to 200 s for this run so that loading the local model
  could not count as a failure.
- **Correctness: pending human review** of a blind sheet. The paid model is chosen only if it is
  right on at least 2 more questions, or cites an expected version on at least 2 more.

## Cost

| Step | Spend |
|---|---|
| OpenAI embeddings (chunks and questions) | $0.102 |
| Paid selector, 10 questions | $0.047 |
| **Total of the $0.50 approved** | **$0.149** |

Sent to OpenAI: fictional corpus chunks and development question texts. No reference answers,
labels, case data or unverified OCR text.

## Limitations

- Small samples (70, 59 and 10 questions); no difference here is established.
- Expected citations are a proxy for relevance: another chunk can answer a question correctly and
  still count as a miss.
- The corpus is fictional and the public questions are not a proxy for the hidden set.
- Local results depend on one laptop GPU; timings will differ elsewhere.
- The selector run covers only questions that reach a model. Database and deadline routes are
  not exercised by it.

## Reproducing

```
uv run python -m scripts.compare_retrieval openai     # paid, cached after the first run
uv run python -m scripts.compare_retrieval report
uv run python -m scripts.compare_retrieval graph      # POLICYPILOT_DOCUMENT_INDEX=corpuslocal
uv run python -m scripts.compare_selectors run --paid # needs an approved budget
```

Raw outputs are under `artifacts/measurement/` and `artifacts/selectors/`, which are not
committed. Selector run id: `20261214T030542Z-2a16da`.
