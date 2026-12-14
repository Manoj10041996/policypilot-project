# PolicyPilot — evaluation report

## Status

| Part | State |
|---|---|
| Retrieval: local against OpenAI embeddings | Done, development questions |
| Retrieval: with and without graph evidence | Done, development questions |
| Passage selector: local against paid | Done; **local `qwen3.5:4b` chosen** |
| Official checkpoints `baseline`, `release_1`, `release_2`, `release_3` | Done, all 117 questions, no paid calls |
| `predictions.jsonl` | 117 lines, from the `release_3` run; 3 validator problems (below) |
| Five failure analyses | Done |

**No answer accuracy is known.** Code can check refusals, dates, quotes and references, but not
whether an answer is right. The only answers judged are the 2 per run given to unanswerable
questions, which code marks wrong; no answer to an answerable question was reviewed by a person.

The measurements that chose the configuration (embeddings, graph, selector) use development
questions only. The official checkpoints run all 117; held-out results appear as counts only, and
were not used to diagnose or change anything.

## Official checkpoints

| Checkpoint | Run id | Commit | Result |
|---|---|---|---|
| `baseline` | `20261214T032919Z-13ce3c` | `4c4a4d2` | complete |
| `release_1` | `20261214T041138Z-7e842e` | `c0d17aa` | complete |
| `release_2` | `20261214T045011Z-4059be` | `adc3dd1` | complete |
| `release_3` | `20261214T131801Z-6edb49` | `88f9e65` | complete |

The four runs share one code digest (`cab20e5a1d76…`), one reference commit and one
configuration; only the release number differs. The commits differ only in documentation. Two
things the run manifest does not show: it lists the settings `gpt-6.1-terra` and
`text-embedding-3-large`, but neither was called (the selector was the local model and the index
is Stella); and it does not record the Ollama model digest, which was checked by hand.

One serving setting differs: Ollama's prompt cache was on for `baseline`, `release_1` and
`release_2` and off for this `release_3` run. An earlier `release_3` run had it on, and on the 112
questions that both answered or refused, the answers, citations and outcomes are identical.

### Every `release_3` attempt

| Run id | What happened | Used |
|---|---|---|
| `20261214T053758Z-da04ad` | 3 questions not run: the Neo4j session expired | no |
| `20261214T061827Z-4caf22` | stopped after 2 questions when the session running it ended | no |
| `20261214T062433Z-bd9963` | stopped for low memory after 105 questions | no |
| `20261214T130320Z-1247a1` | stopped after 10 questions, 1 `tool_failure` | no |
| `20261214T130638Z-f53839` | stopped after 17 questions, 7 `tool_failure`; cause not found, other runs were using the laptop | no |
| `20261214T131801Z-6edb49` | all 117 questions ran | **yes** |

The other three checkpoints ran once each.

### Outcomes

| Outcome (of 117) | baseline | release_1 | release_2 | release_3 |
|---|---|---|---|---|
| Answered, not judged | 67 | 67 | 65 | 67 |
| Answered, judged wrong | 2 | 2 | 2 | 2 |
| Wrongly refused | 41 | 41 | 41 | 41 |
| Rightly refused | 5 | 5 | 5 | 5 |
| Execution error | 2 | 2 | 4 | 2 |
| Not run | 0 | 0 | 0 | 0 |

An execution error is neither an answer nor a refusal. All four runs have the same two unusable
model replies (failure 4 below; one development and one held-out question). `release_2` also has
two database questions (`Q094`, `Q095`) whose case-database query was stopped at its 5 second
limit, when other queries in that run took under half a second or so; this points to load on the
laptop, not to the release.

### Citations, dates and references

| Measure | baseline | release_1 | release_2 | release_3 |
|---|---|---|---|---|
| Cited document versions that the reference also cites | 62/103 | 60/99 | 61/102 | 62/102 |
| Reference document versions that were cited | 62/188 | 60/188 | 61/186 | 62/188 |
| Quotes verbatim in the cited version | 124/124 | 121/121 | 129/129 | 126/126 |
| `as_of` correct | 115/115 | 115/115 | 113/113 | 115/115 |
| Regulation references correct | 5/28 | 5/28 | 5/26 | 5/28 |
| Expected tool used | 14/15 | 14/15 | 12/13 | 14/15 |
| Key facts present in the answer | 29/50 | 29/50 | 29/48 | 29/50 |
| Citations of the right document, wrong version | 1 | 1 | 1 | 0 |
| Median latency (s) | 12.2 | 12.1 | 12.9 | 11.6 |
| 95th percentile latency (s) | 33.4 | 30.3 | 50.3 | 12.8 |

Latency is not comparable between runs: machine load and the prompt cache setting differed.

Quotes are verbatim because code copies them from the stored text; that does not show that a quote
answers the question.

### By question type

Each cell: answered / refused / errors, then reference document versions cited.

| Type | n | baseline | release_1 | release_2 | release_3 |
|---|---|---|---|---|---|
| as_of | 14 | 11/3/0, 19/34 | 11/3/0, 17/34 | 11/3/0, 18/34 | 11/3/0, 19/34 |
| conflict | 7 | 1/5/1, 1/20 | 1/5/1, 1/20 | 1/5/1, 1/20 | 1/5/1, 1/20 |
| database | 7 | 7/0/0, 0/7 | 7/0/0, 0/7 | 5/0/2, 0/5 | 7/0/0, 0/7 |
| deadline_calc | 8 | 8/0/0, 1/16 | 8/0/0, 1/16 | 8/0/0, 1/16 | 8/0/0, 1/16 |
| decision_detail | 6 | 4/2/0, 4/6 | 4/2/0, 4/6 | 4/2/0, 4/6 | 4/2/0, 4/6 |
| document_detail | 30 | 17/13/0, 16/30 | 17/13/0, 16/30 | 17/13/0, 16/30 | 17/13/0, 16/30 |
| fact | 20 | 13/6/1, 17/56 | 13/6/1, 17/56 | 13/6/1, 17/56 | 13/6/1, 17/56 |
| multi_hop | 8 | 2/6/0, 1/9 | 2/6/0, 1/9 | 2/6/0, 1/9 | 2/6/0, 1/9 |
| report_detail | 10 | 4/6/0, 3/10 | 4/6/0, 3/10 | 4/6/0, 3/10 | 4/6/0, 3/10 |
| unanswerable | 7 | 2/5/0, 0/0 | 2/5/0, 0/0 | 2/5/0, 0/0 | 2/5/0, 0/0 |

### Development and held-out

| Split | Outcome | baseline | release_1 | release_2 | release_3 |
|---|---|---|---|---|---|
| development | Answered, not judged | 47 | 47 | 45 | 47 |
| development | Answered, judged wrong | 2 | 2 | 2 | 2 |
| development | Wrongly refused | 30 | 30 | 30 | 30 |
| development | Rightly refused | 3 | 3 | 3 | 3 |
| development | Execution error | 1 | 1 | 3 | 1 |
| heldout | Answered, not judged | 20 | 20 | 20 | 20 |
| heldout | Answered, judged wrong | 0 | 0 | 0 | 0 |
| heldout | Wrongly refused | 11 | 11 | 11 | 11 |
| heldout | Rightly refused | 2 | 2 | 2 | 2 |
| heldout | Execution error | 1 | 1 | 1 | 1 |

No held-out answer is judged, so "0 judged wrong" says nothing about held-out accuracy.

### What the releases changed

Each question against its own baseline result, over questions that ran in both.

| Run | Ran in both | Answer text changed | Refused to answered | Answered to refused | Citations changed |
|---|---|---|---|---|---|
| release_1 | 115 | 3 | 0 | 0 | 3 |
| release_2 | 113 | 5 | 0 | 0 | 5 |
| release_3 | 115 | 5 | 0 | 0 | 5 |

Whether the changed answers are better or worse is unknown, because they were not reviewed.

## Predictions

`predictions.jsonl` is the `release_3` run: each question at its own `as_of`, with all three
releases applied. The two questions that failed to execute have `refused: false` and say that they
failed, because a failure is not a refusal. `verify_submission --release 3` reports 3 problems:
those two lines, and one database answer that has no document or regulation to cite. Every quote
is verbatim in its cited version. The validator was not changed.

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

A looser filter (one shared subject word, plus a product check) was tried on development questions
after the baseline run (`20261214T125203Z-1601a9`). Wrong refusals fell from 30 to 14, but citation
precision fell from 62.3% to 53.8%, past the 5 point limit fixed beforehand, so it was rejected.
The official runs and predictions use the original filter.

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

- Answer correctness is not measured: no person or approved judge reviewed the answers. Retrieval
  recall, temporal leakage and Pinecone cost are not measured in the checkpoint runs either.
- 41 of 117 questions are wrongly refused, and only 5 of 7 unanswerable ones are refused.
- Small samples (70, 59 and 10 questions) in the measurements; no difference there is established,
  and no interval is claimed for the checkpoint counts.
- Expected citations are a proxy for relevance: another chunk can answer a question correctly and
  still count as a miss.
- The corpus is fictional and the public questions are not a proxy for the hidden set.
- Local results depend on one laptop GPU; timings will differ elsewhere.
- Reference citation quotes do not appear verbatim in our extracted text for 31 of 134
  development citations (6 differ only by the outer `|` of a table row; 25 for reasons not
  diagnosed). A correct citation from those passages may still fail an exact-match grader.
- The selector run covers only questions that reach a model. Database and deadline routes are
  not exercised by it.
- A checkpoint run cannot be resumed. On this laptop one run was stopped for low memory, another
  lost its Neo4j session, and the slowest answers took far longer when memory was tight.
- `run_evaluation --compare` refuses to compare two releases, because the release number is part
  of the configuration hash. The release table above was computed from the saved scores.
- Writing a release's index report once failed with a Windows "access denied" error; running it
  again succeeded. That write has no retry.
- The demo video is not recorded.

## Reproducing

```
uv run python -m scripts.compare_retrieval openai     # paid, cached after the first run
uv run python -m scripts.compare_retrieval report
uv run python -m scripts.compare_retrieval graph      # POLICYPILOT_DOCUMENT_INDEX=corpuslocal
uv run python -m scripts.compare_selectors run --paid # needs an approved budget

# official checkpoints (no paid calls); releases applied and indexed in order
$env:POLICYPILOT_DOCUMENT_INDEX="corpuslocal"; $env:POLICYPILOT_SELECTOR="local"
$env:PINECONE_INDEX_NAME="policypilot-stella"; $env:POLICYPILOT_REQUEST_TIMEOUT_SECONDS="200"
uv run python -m scripts.run_evaluation --checkpoint baseline   # then release_1, release_2, release_3
```

Raw outputs are under `artifacts/measurement/` and `artifacts/selectors/`, which are not
committed. Selector run id: `20261214T030542Z-2a16da`.
