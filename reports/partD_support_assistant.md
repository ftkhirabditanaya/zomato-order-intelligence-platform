# Part D Support Assistant

## D1 Prompt-engineered ticket triage

**Scope:** D1 only. The complete Part D report is **not** finished. No retrieval, retrieval-augmented answering, guardrails, answer evaluation, or later Part D tasks are implemented. Parts A–C are unchanged.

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
- One reproducible sample of 100 from 600 is not broader production evaluation. No calibration, robustness, bias, safety, retrieval, policy grounding, or live-user testing is performed. No D2+ work or complete Part D claim.
- Invalid outputs are counted rather than coerced; a real LM would require monitoring malformed JSON + invalid labels; no such invalid outputs occurred in this deterministic actual run.
