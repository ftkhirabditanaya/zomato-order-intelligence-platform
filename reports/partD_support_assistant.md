# Part D Support Assistant

## D1 Prompt-engineered ticket triage

**Scope (D1 section):** D1 ticket triage only. The complete Part D report is **not** finished; D2 retrieval is documented separately below, while retrieval-augmented answering, guardrails, answer evaluation, and D3+ tasks are not implemented. Parts A–C are unchanged.

### Model versus stub + execution mode

- **Deterministic keyword-rule stub**, not an LLM. No local instruction-tuned model was cached; no suitable model was downloaded; no paid API, hosted service, account, API key, or credentials are used. The machine check found less than 4 GiB free physical memory. This environment explicitly permits the brief's deterministic-stub alternative.
- Required callable: `app.triage.classify_ticket(text, prompt)`. It accepts a customer-support ticket + prompt template and returns exactly one permitted category.
- **Execution:** local deterministic rules; no random sampling; no `temperature`; no `do_sample`; no model generation. Since no Transformers model is loaded, `apply_chat_template`, `BatchEncoding`, `return_dict`, `**inputs`, `do_sample=False`, and greedy decoding are not used. No claim of LLM inference or model-based performance is made. **All metrics below measure this checked-in stub on the specified real sample; they are not LLM results.**
- The stub checks keywords in lowercase ticket text and emits `json.dumps({"category": <permitted_label>})`. A no-keyword-match ticket receives the permitted `account` label; it does not produce invalid output. This fallback is not mapping malformed model JSON to a valid category.
- **Output validation:** output must be a string containing only one valid JSON object; exactly one key, `category`; no extra keys; no markdown/code fence/explanation/additional text; value must be a string exactly equal to one permitted label. Malformed JSON, missing `category`, extra keys, invalid labels, non-string values, duplicate keys, and invalid outputs raise `InvalidTriageOutputError`. Evaluation counts invalid outputs as errors and does **not** silently map them to a valid category. Invalid outputs contribute to accuracy loss + invalid-output rate; they are not a seventh confusion-matrix label; no invalid output occurs in the actual stub run.

### Permitted labels + fixed order

Six permitted labels, in fixed documented order for per-class tables and the 6×6 confusion matrix:

1. `account`
2. `delivery_delay`
3. `food_quality`
4. `payment_failure`
5. `refund`
6. `wrong_item`

### Evaluation sampling procedure

- Source `data/tickets.csv`: 600 synthetic tickets; six categories; original `ticket_id`, `text`, `category`. No source tickets are modified.
- `evaluation_tickets = tickets.sample(100, random_state=42)`, equivalently `tickets.sample(100, random_state=42)`. **Exactly 100 tickets; no stratification; random seed 42.** Sampling is reproducible; re-running with random state 42 returns the same rows.
- **Both prompts are evaluated on the same 100 evaluation tickets.** Input order + evaluation sample are identical. The `text` field alone is passed to `classify_ticket`; ground-truth `category` is used only for scoring; `ticket_id` is not used to match examples or texts. No test-set truth is supplied to classification. No fitting occurs; keyword rules are fixed, not learned or tuned on this evaluation sample.
- Actual evaluation category counts: `account`=13, `delivery_delay`=18, `food_quality`=15, `payment_failure`=23, `refund`=13, `wrong_item`=18. Evaluation contains 78 distinct texts; exact duplicate text inside evaluation cannot create a leakage exception for few-shot selection.
- Reproduction from repository root: `PYTHONPATH=. python -m scripts.partD_d1_triage` or `python -m scripts.partD_d1_triage`. The script prints key metrics + matrices and writes no artifacts. `RANDOM_STATE=42`, `SAMPLE_SIZE=100`; repository-relative `data/`, `prompts/` paths.

### Prompt templates

#### Zero-shot — `prompts/triage_zero_shot.txt`

- **Role:** customer-support triage classifier for a restaurant ordering platform.
- **Task:** read one customer support ticket; classify into its single best permitted category.
- **Six allowed labels:** all six labels above; no others.
- **Constraint:** return exactly one permitted label; no explanation, markdown, additional text, extra keys, or invalid labels; one classification for this ticket.
- **Required output format:** valid JSON object with exactly one key, `category`; value = one permitted label; shape `{"category": "<one permitted label>"}`. The value in angle brackets in the instruction is a placeholder, not a worked example.
- No worked examples.

#### Few-shot — `prompts/triage_few_shot.txt`

Same explicit role, classification task, six permitted labels, exactly-one constraint, strict one-key `category` JSON output; plus **six worked examples, one per category**. Every example is verbatim from `tickets.csv`, not fabricated. All six example ticket texts are checked against exact text strings in the current 100-ticket evaluation sample; `ticket_id` is not used. `assert_few_shot_disjoint` verifies six distinct examples, six categories, valid outputs, and disjointness. The script verifies each `(text, category)` source pair + source `tickets.csv`, and checks availability. Printed acceptance requires at least 11 distinct evaluation-disjoint source texts per category; actual availability checked: `account`=19, `delivery_delay`=17, `food_quality`=15, `payment_failure`=11, `refund`=18, `wrong_item`=14.

Actual checked-in examples:

| category | verbatim ticket text from `tickets.csv` |
|---|---|
| `account` | cannot log in to my account |
| `delivery_delay` | delivery time keeps increasing |
| `food_quality` | found a hair in my food urgent |
| `payment_failure` | payment failed twice on UPI |
| `refund` | I want my money back this is the third time |
| `wrong_item` | you sent the wrong order |

### Metric definitions

- **Accuracy:** correctly classified valid outputs + invalid outputs scored incorrectly; accuracy = correctly classified / 100. Here N=100; no invalid outputs.
- **Invalid-output rate:** invalid-output count / N. Invalid outputs remain invalid; they are not silently mapped to a permitted category. Here invalid-output count = 0 for each prompt.
- **Per-class precision:** TP / (TP + FP); **per-class recall:** TP / (TP + FN). All six permitted classes always appear; **zero-division = 0**. Invalid outputs are incorrectly scored for accuracy + reduce recall for the actual class; invalid outputs are not inserted into 6×6 cells; per-class precision denominators contain only valid predictions; per-class recall denominators retain actual-class examples. No invalid outputs in this actual run.
- **Confusion matrix:** complete 6×6; rows = actual; columns = predicted; fixed order above. All six row + column labels always appear; cells are integer counts. Valid-output cells + invalid-output count account for evaluation; invalid outputs are not a seventh label. Here no invalid outputs and no off-diagonal cells; matrix cells sum to 100.

### Zero-shot results

**Prompt:** `prompts/triage_zero_shot.txt`; no worked examples.

- **Accuracy:** 1.000000
- **Invalid-output rate:** 0.000000 (0/100)
- **Invalid-output count:** 0

**Per-class precision + recall:**

| category | precision | recall |
|---|---:|---:|
| account | 1.000000 | 1.000000 |
| delivery_delay | 1.000000 | 1.000000 |
| food_quality | 1.000000 | 1.000000 |
| payment_failure | 1.000000 | 1.000000 |
| refund | 1.000000 | 1.000000 |
| wrong_item | 1.000000 | 1.000000 |

**Complete 6×6 confusion matrix** (rows = actual; columns = predicted; order: `account`, `delivery_delay`, `food_quality`, `payment_failure`, `refund`, `wrong_item`):

| actual \ predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 15 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 18 |

### Few-shot results

**Prompt:** `prompts/triage_few_shot.txt`; six real worked examples; exact-text disjoint from evaluation; one per category.

- **Accuracy:** 1.000000
- **Invalid-output rate:** 0.000000 (0/100)
- **Invalid-output count:** 0

**Per-class precision + recall:**

| category | precision | recall |
|---|---:|---:|
| account | 1.000000 | 1.000000 |
| delivery_delay | 1.000000 | 1.000000 |
| food_quality | 1.000000 | 1.000000 |
| payment_failure | 1.000000 | 1.000000 |
| refund | 1.000000 | 1.000000 |
| wrong_item | 1.000000 | 1.000000 |

**Complete 6×6 confusion matrix** (rows = actual; columns = predicted; order: `account`, `delivery_delay`, `food_quality`, `payment_failure`, `refund`, `wrong_item`):

| actual \ predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 15 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 18 |

### What changed between zero-shot and few-shot

**No predictions changed:** 0/100 outputs differed; accuracy change **+0.000000**; invalid-output rate change **+0.000000**; per-class precision + recall changes are 0 for every class. The six disjoint worked examples were included in the few-shot prompt, but the disclosed keyword-rule stub bases output only on ticket text; both templates produce identical results on this evaluation. **This measures stub reproducibility, not an LLM few-shot effect.** For a real instruction-tuned model, few-shot examples could change outputs + metrics, but no such model was run; no benefit is claimed.

### Limitations

- Deterministic keyword matching is not language-model inference; perfect accuracy on this reproducible synthetic 100-ticket sample does **not** establish production accuracy or improved prompting.
- The source has only synthetic tickets built from repeated base complaints + suffix variations; apparent accuracy can be inflated. Exact-text disjointness between six examples + evaluation does not establish semantic disjointness from base patterns.
- One reproducible sample of 100 from 600 is not broader production evaluation. No calibration, robustness, bias, safety, retrieval assessment, policy grounding, or live-user testing is performed in D1. No D3+ work or complete Part D claim.
- Invalid outputs are counted rather than coerced; a real LM would require monitoring malformed JSON + invalid labels; no such invalid outputs occurred in this deterministic actual run.

## D2 Persistent retrieval index

**Scope:** D2 only. This section covers the corpus, embeddings, chunking, persistent ChromaDB collection, and one metadata-filtered query. D3 retrieval strategies, BM25/hybrid/re-ranking, RAG answer generation, guardrails, and answer evaluation are **not** implemented. Parts A–C and D1 behaviour are unchanged.

### Corpus construction

- Source: `data/help_center.json`; exactly **18** policy documents.
- The loader validates list shape, exact count, unique `doc_id`, non-empty policy text, documented ID prefix, and that every indexed string contains both the exact ID and the exact text.
- Source order is preserved; the source JSON is never written (SHA-256 checked before/after the build).
- Indexed string format: **`<doc_id>: <text>`**. For example, `ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.` The policy ID is part of the searchable text because customers quote identifiers.
- Category metadata is derived from the documented ID prefix:

| prefix | category | documents |
|---|---|---|
| `RF` | `refund` | `ZPOL-RF-01`, `ZPOL-RF-02`, `ZPOL-RF-03` |
| `DL` | `delivery_delay` | `ZPOL-DL-01`, `ZPOL-DL-02` |
| `PY` | `payment` | `ZPOL-PY-01`, `ZPOL-PY-02` |
| `AC` | `account` | `ZPOL-AC-01`, `ZPOL-AC-02` |
| `QL` | `food_quality` | `ZPOL-QL-01`, `ZPOL-QL-02` |
| `PR` | `promotion` | `ZPOL-PR-01`, `ZPOL-PR-02` |
| `SF` | `safety` | `ZPOL-SF-01`, `ZPOL-SF-02` |
| `GC` | `gift_card` | `ZPOL-GC-04` |
| `RP` | `restaurant_partner` | `ZPOL-RP-07`, `ZPOL-RP-09` |

### Embedding model / fallback

- **TF-IDF fallback, not a sentence-embedding model.** No `all-MiniLM-L6-v2` or other sentence-embedding model was cached locally; no model download, paid API, key, credential, or hosted service is used. Only about 0.48 GiB physical memory was available at build time. The brief explicitly permits TF-IDF vectors with cosine similarity as the dense stand-in.
- Backend: scikit-learn `TfidfVectorizer` with lowercase text, L2 normalisation, smoothed IDF, sublinear TF, word unigrams + bigrams, and token pattern `(?u)\b\w+\b`. The same fitted vectorizer embeds every document/chunk and every query.
- Actual embedding dimension (vocabulary size): **526**.
- Actual count: **18** embeddings, one per chunk/document. Dimensions are consistent, all values are finite, and there are no NaN or infinite values.
- Normalisation: every embedding has unit L2 length; the maximum absolute deviation from 1.0 is **1.11e-16**, well inside the required **1e-6** tolerance.
- The fitted vectorizer is persisted as `chroma_store/tfidf_vectorizer.joblib`, which is a generated Git-ignored artifact.

### Chunking and measured lengths

- Splitter: a small, tested recursive character splitter equivalent, chunk size **300**, overlap 0, separators `\n\n`, `\n`, `. `, space, then a hard character split. The installed `langchain_text_splitters` package cannot be imported in this environment because its `sentence_transformers` → `transformers` → TensorFlow chain fails against NumPy 2.4.4; the tested equivalent avoids that broken import and uses no network.
- Actual maximum policy-text length: **130 characters** (`ZPOL-RF-02`).
- Actual maximum indexed-string length: **142 characters** (`ZPOL-RF-02`).
- Chunks produced: **18**. Every policy remains exactly **one chunk**; longest chunk is **142 characters**.
- Why splitting would damage these policies: each policy is a short, self-contained statement. A smaller chunk would separate the policy ID from the clause it identifies, break the `"<doc_id>: <text>"` relationship, and leave partial clauses without standalone meaning. One document = one chunk keeps the searchable identifier and the complete policy together.

### ChromaDB configuration and persistence

- Installed `chromadb==1.5.9`; a persistent local client (`chromadb.PersistentClient`) is used with anonymised telemetry disabled.
- Collection name: **`zomato_help_center`**.
- Distance metric is explicitly configured, not left at Chroma's default: `configuration={"hnsw": {"space": "cosine"}}`.
- Record metadata contains at least `{"category": <category>}`, plus `doc_id`, `chunk_index`, and `chunk_count`; collection metadata records the backend, dimension, and chunk size.
- Persistence location: `chroma_store/` at the repository root. `.gitignore` already ignores `chroma_store/`, so the generated database is not committed; the rebuild script is committed.
- Collection count after build: **18**; IDs are unique and aligned with the source chunks.
- Chroma returns a **distance**, so cosine similarity is computed as **`1 - distance`**. Tests independently recompute cosine similarity from the stored vectors and verify the conversion.

### Metadata-filtered query

Rebuild/reopen command: `python -m scripts.partD_build_index`.

- Query: `My order was cancelled before the restaurant accepted it, when will I get my refund?`
- Metadata filter: `{"category": "refund"}`.

| doc_id | category | distance | similarity |
|---|---|---:|---:|
| `ZPOL-RF-02` | `refund` | 0.675069 | 0.324931 |
| `ZPOL-RF-03` | `refund` | 0.866599 | 0.133401 |
| `ZPOL-RF-01` | `refund` | 0.944934 | 0.055066 |

- All returned records are refund policies; no other category leaked through the filter.
- After closing the client and reopening the same directory with a **new** persistent client, the count is **18**, dimension is **526**, the top document is **ZPOL-RF-02**, and the query succeeds.
- Collection count equals the source chunk count: **18**.

### Limitations

- TF-IDF is lexical, not a sentence-embedding model. It does not capture synonymy or semantics as a trained embedding model would; the refund query above is a demonstration, not a retrieval-quality evaluation.
- D2 demonstrates only one metadata-filtered query. The 16-question comparison of dense/BM25/hybrid/re-ranked retrievers, Hit Rate/MRR, RAG answering, guardrails, and answer evaluation belong to D3+ and are not implemented.
- The corpus is 18 synthetic policy documents. No production corpus, scale, concurrency, sharding, or hosted vector store is tested.
- The source JSON is immutable, but the Chroma database and vectorizer are local generated artifacts; another machine must rerun the build script.
- No D3+ work or complete Part D claim is made.
