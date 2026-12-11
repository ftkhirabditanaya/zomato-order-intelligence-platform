"""Reproduce Part D Task 1 only: prompt-engineered ticket triage evaluation.

Deterministic keyword-rule stub, not LLM inference. Reads repository-relative data;
writes no artifacts. Creates no retrieval/guardrails/RAG or Part D2+ work.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.triage import (
    ALLOWED_LABELS,
    FewShotExample,
    assert_few_shot_disjoint,
    evaluate_triage,
    extract_few_shot_examples,
    metrics_markdown,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
PROMPTS = PROJECT_ROOT / "prompts"
RANDOM_STATE = 42
SAMPLE_SIZE = 100
MODEL_OR_STUB = "deterministic keyword-rule stub; no LLM inference or model-based performance claims"
EXECUTION_MODE = "local deterministic stub; output one JSON object; no sampling/temperature; no downloads/credentials/APIs"
FEW_SHOT_COMPARISON_SUFFIX = "This measures stub reproducibility, not an LLM few-shot effect."


def _read_prompt(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


def _few_shot_source_and_disjointness(tickets: pd.DataFrame, evaluation_texts: set[str], prompt: str) -> list[FewShotExample]:
    examples = assert_few_shot_disjoint(prompt, evaluation_texts)
    source_pairs = {(str(row.text), str(row.category)) for row in tickets.itertuples(index=False)}
    for example in examples:
        if (example.text, example.category) not in source_pairs:
            raise AssertionError(f"few-shot example was not found verbatim in tickets.csv: {example!r}")

    unused = tickets[~tickets["text"].astype(str).isin(evaluation_texts)].copy()
    available = unused.drop_duplicates(["category", "text"]).groupby("category").size()
    for label in ALLOWED_LABELS:
        if int(available.get(label, 0)) < 1:
            raise AssertionError(f"no evaluation-disjoint example available for {label}")
    return examples


def few_shot_comparison(zero_shot: dict[str, Any], few_shot: dict[str, Any]) -> str:
    """Actual output/metric changes between prompt variants on identical evaluation tickets."""
    zero_predictions = zero_shot["predicted"]
    few_predictions = few_shot["predicted"]
    if len(zero_predictions) != len(few_predictions):
        raise ValueError("prompt evaluations are not aligned")
    n_changed = sum(before != after for before, after in zip(zero_predictions, few_predictions))
    accuracy_delta = float(few_shot["accuracy"]) - float(zero_shot["accuracy"])
    invalid_delta = float(few_shot["invalid_output_rate"]) - float(zero_shot["invalid_output_rate"])
    if n_changed == 0:
        return (
            "No predictions changed: 0/100 outputs differed; accuracy change +0.000000; invalid-output rate change +0.000000. "
            "The six disjoint worked examples were included in the few-shot prompt, but the disclosed deterministic keyword stub "
            "bases output only on ticket text, so both prompt templates produce identical results on this evaluation. "
            + FEW_SHOT_COMPARISON_SUFFIX
        )
    return (
        f"Few-shot changed {n_changed}/{len(zero_predictions)} outputs; accuracy changed by {accuracy_delta:+.6f}; "
        f"invalid-output rate changed by {invalid_delta:+.6f}; both prompts used identical evaluation tickets. "
        + FEW_SHOT_COMPARISON_SUFFIX
    )


def evaluate_d1() -> dict[str, Any]:
    """Run both prompts on exactly the same reproducible 100-ticket evaluation sample."""
    tickets_path = DATA / "tickets.csv"
    tickets = pd.read_csv(tickets_path).reset_index(drop=True)
    tickets_before = tickets.copy(deep=True)
    if len(tickets) != 600:
        raise AssertionError(f"expected 600 tickets; got {len(tickets)}")

    evaluation = tickets.sample(100, random_state=42).copy()
    evaluation_before = evaluation.copy(deep=True)
    if len(evaluation) != SAMPLE_SIZE:
        raise AssertionError("evaluation sample must contain exactly 100 tickets")
    evaluation_reproducible = tickets.sample(100, random_state=42).copy()
    pd.testing.assert_frame_equal(evaluation, evaluation_reproducible)

    evaluation_texts = set(evaluation["text"].astype(str))
    evaluation_texts_before = set(evaluation_texts)
    zero_shot_prompt = _read_prompt("triage_zero_shot.txt")
    few_shot_prompt = _read_prompt("triage_few_shot.txt")
    few_shot_examples = _few_shot_source_and_disjointness(tickets, evaluation_texts, few_shot_prompt)
    # Re-check exact text-level disjointness independently + against current evaluation.
    assert_few_shot_disjoint(few_shot_prompt, evaluation_texts)
    if evaluation_texts != evaluation_texts_before:
        raise AssertionError("evaluation texts mutated")

    # Both evaluations receive the same evaluation rows; truth `category` is scoring only.
    zero_shot = evaluate_triage(evaluation.copy(deep=True), zero_shot_prompt, _classify_ticket)
    few_shot = evaluate_triage(evaluation.copy(deep=True), few_shot_prompt, _classify_ticket)
    pd.testing.assert_frame_equal(evaluation, evaluation_before)
    pd.testing.assert_frame_equal(tickets, tickets_before)

    unused = tickets[~tickets["text"].astype(str).isin(evaluation_texts)].copy()
    available = unused.drop_duplicates(["category", "text"]).groupby("category").size()
    unused_distinct_counts = {label: int(available.get(label, 0)) for label in ALLOWED_LABELS}
    for label in ALLOWED_LABELS:
        if unused_distinct_counts[label] < 1:
            raise AssertionError(f"not enough unused examples for {label}")
    # Original printed acceptance says at least 11 distinct unused texts per category.
    for label in ALLOWED_LABELS:
        if unused_distinct_counts[label] < 11:
            raise AssertionError(f"at least 11 distinct unused texts required for {label}; got {unused_distinct_counts[label]}")

    return {
        "tickets": tickets,
        "evaluation": evaluation,
        "zero_shot": zero_shot,
        "few_shot": few_shot,
        "zero_shot_prompt": zero_shot_prompt,
        "few_shot_prompt": few_shot_prompt,
        "few_shot_examples": few_shot_examples,
        "few_shot_comparison": few_shot_comparison(zero_shot, few_shot),
        "evaluation_category_counts": evaluation["category"].value_counts().sort_index().to_dict(),
        "evaluation_unique_texts": int(evaluation["text"].nunique()),
        "unused_distinct_counts": unused_distinct_counts,
    }


def _classify_ticket(text: str, prompt: str) -> str:
    """Small wrapper keeps classifier injection stable; calls required `classify_ticket`."""
    from app.triage import classify_ticket

    return classify_ticket(text, prompt)


def render_d1_report() -> str:
    """Render actual computed D1 metrics + explanations; do not claim complete Part D."""
    result = evaluate_d1()
    zero = result["zero_shot"]
    few = result["few_shot"]
    labels = ", ".join(f"`{label}`" for label in ALLOWED_LABELS)
    few_shot_examples: list[FewShotExample] = result["few_shot_examples"]
    examples_table = ["| category | verbatim ticket text from `tickets.csv` |", "|---|---|"]
    for example in sorted(few_shot_examples, key=lambda item: ALLOWED_LABELS.index(item.category)):
        safe_text = example.text.replace("|", "\\|")
        examples_table.append(f"| {example.category} | {safe_text} |")

    evaluation_counts = ", ".join(f"`{key}`={value}" for key, value in result["evaluation_category_counts"].items())
    unused_counts = ", ".join(f"`{key}`={value}" for key, value in result["unused_distinct_counts"].items())

    return f"""# Part D Support Assistant

## D1 Prompt-engineered ticket triage

**Scope:** D1 only. This report does not claim complete Part D; retrieval, RAG, guardrails, evaluation expansion, and later milestones are not started.

### Model versus stub details + execution mode

- **Model versus stub:** {MODEL_OR_STUB}. No paid APIs, API keys, credentials, account-gated services, model downloads, or LLM inference are used.
- **Execution mode:** {EXECUTION_MODE}; generated locally on deterministic keyword rules. The required `classify_ticket(text, prompt)` signature is preserved. Both `do_sample=False` and deterministic greedy decoding are irrelevant for this stub; no `temperature=0` sampling combination is used.
- **Why stub:** no suitable cached local instruction-tuned model was found; no download was permitted or attempted; the machine check showed less than 4 GiB free physical memory. The original brief explicitly permits a deterministic keyword-rule stub when a suitable local model cannot run.
- **Determinism + validation:** output is exactly one JSON object with exactly one key, `category`; value must be exactly one permitted label. Malformed JSON, missing `category`, extra keys, invalid labels, non-string values, and duplicate keys raise `InvalidTriageOutputError`; invalid/unparsable outputs are errors and are never silently mapped to a valid category. Evaluation converts invalid outputs to no valid prediction and counts `invalid_output_rate`; it never rewrites them as a permitted label.
- **Repository reproduction:** from repository root, `PYTHONPATH=. python -m scripts.partD_d1_triage` or `python -m scripts.partD_d1_triage`. No report/data artifacts are rewritten by this script; it prints metrics.

### Evaluation sampling procedure

1. Read `data/tickets.csv`, which has 600 tickets across six categories; no ticket IDs are used to match few-shot text.
2. `evaluation_tickets = tickets.sample(100, random_state=42)`, exactly `tickets.sample(100, random_state=42)`; sample size 100; no stratification. Re-running `.sample(100, random_state=42)` reproduces the same rows; results are printed deterministically.
3. Use **the same 100 evaluation tickets for both prompts**. Evaluation uses original `text` only for classification; original `category` is used only for scoring. The input frame is not mutated. Random seed is 42.
4. Observed evaluation category counts: {evaluation_counts}. Evaluation has {result['evaluation_unique_texts']} distinct ticket texts; duplicate exact texts inside evaluation do not permit few-shot leakage because examples are checked against evaluation **text strings**, not `ticket_id`.
5. Few-shot examples come verbatim from `tickets.csv`, not fabricated. Six worked examples, one per category, are chosen only from texts not occurring anywhere in this evaluation sample. `assert_few_shot_disjoint` compares exact text strings and verifies six categories + disjointness. Every example `(text, category)` is checked against source `tickets.csv`.
6. Programmatically checked distinct evaluation-disjoint source texts per category (at least 11 required): {unused_counts}.

### Prompt templates

- **Fixed label order** for metrics + confusion matrix: {labels}.
- **Zero-shot** `prompts/triage_zero_shot.txt`: explicit customer-support triage role; classify one ticket; all six permitted labels; return exactly one permitted label; no explanation/extra keys/markdown/additional text; required output `{{"category": "<one permitted label>"}}`, which is a placeholder, not an extra worked example; output JSON has exactly one key `category`.
- **Few-shot** `prompts/triage_few_shot.txt`: same role, task, six labels, exactly-one constraint, strict one-key JSON output; plus six worked examples, one per category, selected from real tickets outside evaluation. The following are actual checked-in examples:

{chr(10).join(examples_table)}

### Zero-shot results

**Prompt:** `prompts/triage_zero_shot.txt`; no worked examples.

{metrics_markdown(zero)}

### Few-shot results

**Prompt:** `prompts/triage_few_shot.txt`; six worked examples, one per category; exact-text disjoint from evaluation.

{metrics_markdown(few)}

### What few-shot changed + limitations

{result['few_shot_comparison']}

- **Metric definitions:** accuracy = correctly classified / 100; invalid-output rate = invalid-output count / 100; per-class precision = TP / (TP + FP), per-class recall = TP / (TP + FN), with **zero-division = 0**; permitted labels always appear in fixed order in per-class tables + 6×6 matrix. Confusion rows are actual labels, columns are predicted labels. No invalid outputs are converted to a valid category. If invalid outputs occur, accuracy counts them incorrectly + per-class recall decreases for the actual class; invalid-output rate + accuracy reflect errors; invalid outputs are not counted as a seventh label + are not silently inserted into 6×6 cells; per-class precision denominators contain only valid predictions; per-class recall denominators retain actual-class examples. In this actual run invalid-output count is {zero['invalid_output_count']} for zero-shot + {few['invalid_output_count']} for few-shot.
- **Actual results, not hardcoded:** all numbers above are computed by `evaluate_triage` on this checked-in deterministic stub + actual `data/tickets.csv`, reproducible with `python -m scripts.partD_d1_triage`. No model-based performance is claimed.
- **Stub limitation:** keyword rules are not language-model inference. They cannot generalize like an instruction-tuned LLM; exact string disjointness does not establish semantic disjointness; synthetic repeated base complaints + suffix variations can inflate apparent accuracy. Few-shot examples influence a real instruction model only if one is run; here identical results do **not** show a few-shot benefit. Both prompts are nevertheless evaluated on identical tickets.
- **Dataset limitation:** evaluation is one reproducible 100-ticket sample from 600 synthetic tickets, not a broader production evaluation. No retrieval or policy correctness is assessed. Later Part D tasks remain unimplemented.
"""


def main() -> None:
    print(render_d1_report())


if __name__ == "__main__":
    main()
