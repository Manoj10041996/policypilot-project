# PolicyPilot — evaluation report

## Status

| Part | State |
|---|---|
| Retrieval: local against OpenAI embeddings | Done, development questions |
| Retrieval: with and without graph evidence | Done, development questions |
| Passage selector: local against paid | Done; **local `qwen3.5:4b` chosen** |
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

### Correctness and decision

The rule, fixed beforehand: the paid model is chosen only if it is right on at least 2 more
questions, or cites an expected version on at least 2 more.

| Questions | Verdict for both models | How judged |
|---|---|---|
| 2 that differ | neither answer correct | the user, on the blind sheet; then checked against the reference answer and source text at the user's request |
| 3 identical refusals of answerable questions | wrong | by code (the question has an answer) |
| 1 identical refusal of an unanswerable question | correct | by code |
| 4 identical answers | not judged | they cannot change the choice |

So each model is right on at least 1 and at most 5 of the 10. Neither has any advantage, and the
paid model cites no more expected versions, so **the free local model is selected**.

The two differing questions:

- One asks for the owner and due date of an audit finding's management response. One model
  refused; the other quoted the finding but neither name nor date, which sit in a table row of the
  same report that was not offered as the answer.
- One asks whether a 45-day limit still applies in all cases. One model declined to choose between
  differing periods; the other quoted the 45-day sentence and omitted the next sentence, which
  extends it to 90 days for point-of-sale, foreign and new-account transfers. That answer would
  mislead an analyst.

## Frozen configuration for the official checkpoints

| Setting | Value |
|---|---|
| Selector | `policypilot-select` (Ollama digest `bb04a31f19b8`), from `qwen3.5:4b` (`d8b0f5e9760c`), 16k context |
| Embeddings | `stella_en_400M_v5` revision `ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20` |
| Index | workspace `corpuslocal`, Pinecone `policypilot-stella` |
| Request timeout, retries, agent steps | 200 s (as in the selector comparison), 2, 8 |
| Live regulation APIs | off; versioned local text only |
| Paid model calls | none (`--allow-paid` is not given) |

Each run's manifest records the commit, a hash of the code and the configuration hash. Runs are
compared only when those match.

## Five failures (baseline, development questions)

Diagnosed only on development questions. None has been fixed: the configuration was frozen before
the official runs, so that the four checkpoints stay comparable.

**1. The relevance filter rejects correct passages (the largest cause).** After the model chooses
passages, code keeps one only if it matches one of 10 known duties or shares at least half of the
question's subject words. *Q010, "How long does Harborline keep dispute case files?"* needs two of
`dispute`, `file`, `keep` in one passage; policy text says "retain". Of 30 development questions
wrongly refused that have reference quotes, **21 would have every reference quote rejected by this
filter** even with perfect retrieval and selection. It also rejects the reference quotes of 10 of
47 answered ones, which were answered from other text. Fix: judge relevance from the question and
passage meaning, or apply the word rule only when the duty is named.

**2. Different duties reported as a conflict.** *Q064* asks which letter carries the 2-day
provisional credit notice. The answer refuses because "within 2 business days after crediting the
account" (telling the customer) and "mailed within 3 business days" (mailing notices) share a
topic and differ in number. Code compares numbers, not what each sentence governs. Fix: require the
same trigger event before calling two periods a conflict.

**3. Out-of-scope questions answered with a near neighbour.** *Q079* asks the maximum provisional
credit on a **mortgage payment** dispute and is answered with the 45-day electronic-transfer rule;
*Q076* asks about **commercial** cards and is answered from the consumer card procedure. The
filter checks the duty's words, not the product. Fix: refuse when the product named in the question
is in no eligible passage.

**4. The local model returns an unusable reply.** *Q016* (a debit card liability question) ended as
an execution error after all attempts returned text that was not the required list of passage
identifiers. 2 of 117 baseline questions ended this way. Fix: constrain the reply with a JSON
schema.

**5. A table row is retrieved poorly and cited badly.** *Q126* asks for the owner and due date of
an audit finding. They sit in a table row; the finding's sentence elsewhere was offered and
quoted, so the answer omitted both. Our extracted rows also lack the outer `|` that the reference
quote has, so even the right row may not match an exact-quote grader. Fix: keep a table row with
its column headings as one evidence span, and match the grader's row format.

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
- Reference citation quotes do not appear verbatim in our extracted text for 31 of 134
  development citations (6 differ only by the outer `|` of a table row; 25 for reasons not
  diagnosed). A correct citation from those passages may still fail an exact-match grader.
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
