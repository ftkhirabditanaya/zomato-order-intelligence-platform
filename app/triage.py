"""Deterministic D1 ticket triage: strict JSON output + six-label evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

ALLOWED_LABELS: tuple[str, ...] = (
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
)
LABELS = ALLOWED_LABELS
CATEGORY_KEY = "category"
OUTPUT_KEYS = frozenset({CATEGORY_KEY})

class InvalidTriageOutputError(ValueError):
    """Model output is malformed, has invalid keys, or has a non-permitted label."""


@dataclass(frozen=True)
class FewShotExample:
    """One worked ticket/category example extracted from a few-shot prompt."""

    text: str
    category: str


# Ordered keyword rules are a disclosed deterministic stub, not an LLM classifier.
KEYWORD_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "refund",
        (
            "refund",
            "reimbursement",
            "money back",
            "refund amount",
            "refund the amount",
            "cancelled order",
            "canceled order",
        ),
    ),
    (
        "wrong_item",
        (
            "wrong",
            "different dish",
            "missing",
            "someone else",
            "half of the items",
            "item is missing",
            "items are missing",
            "wrong_item",
        ),
    ),
    (
        "payment_failure",
        (
            "payment failed",
            "money was deducted",
            "money deducted",
            "order failed",
            "charged two",
            "charged twice",
            "card declined",
            "amount debited",
            "wallet balance",
            "balance deducted",
            "payment_failure",
            "debited",
            "deducted",
            "declined",
            "payment",
            "upi",
            "card",
        ),
    ),
    (
        "food_quality",
        (
            "cold",
            "stale",
            "tasted bad",
            "smelled off",
            "smelled bad",
            "smell",
            "hair",
            "soggy",
            "undercooked",
            "oily",
            "poor quality",
            "bad food",
            "food quality",
            "food_quality",
        ),
    ),
    (
        "delivery_delay",
        (
            "late",
            "not reached",
            "after an hour",
            "delivery time",
            "waiting",
            "still waiting",
            "rider",
            "order is very late",
            "delivery_delay",
        ),
    ),
    (
        "account",
        (
            "account",
            "cannot log in",
            "can't log in",
            "log in",
            "login",
            "otp",
            "phone number",
            "saved address",
            "change my phone",
            "update my saved address",
            "delete my account",
            "account access",
        ),
    ),
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidTriageOutputError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def parse_ticket_output(completion: str) -> str:
    """Return one permitted category or raise `InvalidTriageOutputError`; never coerce."""
    if not isinstance(completion, str):
        raise InvalidTriageOutputError("output must be a string containing JSON")
    try:
        parsed = json.loads(completion, object_pairs_hook=_reject_duplicate_keys)
    except InvalidTriageOutputError:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise InvalidTriageOutputError(f"malformed JSON output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise InvalidTriageOutputError("output JSON must be an object with exactly one key `category`")

    keys = set(parsed.keys())
    if CATEGORY_KEY not in keys:
        raise InvalidTriageOutputError(f"missing key `category`; keys={sorted(keys)}")
    extra_keys = keys - OUTPUT_KEYS
    if extra_keys:
        raise InvalidTriageOutputError(f"extra keys are forbidden; extra={sorted(extra_keys)}")
    if keys != OUTPUT_KEYS:
        raise InvalidTriageOutputError("output JSON must have exactly one key `category`")

    category = parsed[CATEGORY_KEY]
    if not isinstance(category, str):
        raise InvalidTriageOutputError("category value must be a string permitted label")
    if category not in ALLOWED_LABELS:
        raise InvalidTriageOutputError(f"invalid category {category!r}; permitted={list(ALLOWED_LABELS)}")
    return category


def _keyword_category(text: str) -> str:
    """Small deterministic keyword-rule stub for synthetic support triage."""
    normalized = text.casefold().replace("\u2019", "'").replace("_", " ")
    for label, keywords in KEYWORD_RULES:
        if any(keyword in normalized for keyword in keywords):
            return label
    # No keyword match: return a permitted valid label, not invalid/malformed output.
    return "account"


def _generate_completion(text: str, prompt: str) -> str:
    """Generate deterministic stub output; `prompt` is accepted but not sampled."""
    del prompt  # Prompt variants are evaluated; keyword stub output depends on ticket text.
    return json.dumps({CATEGORY_KEY: _keyword_category(text)}, separators=(",", ":"), sort_keys=True)


def classify_ticket(text: str, prompt: str) -> str:
    """Classify `text` using `prompt`; return one permitted label or reject invalid output."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if not prompt.strip():
        raise ValueError("prompt must not be empty")

    completion = _generate_completion(text, prompt)
    return parse_ticket_output(completion)


# One output line in checked-in few-shot prompts: `Output: {"category": "..."}`.
_FEW_SHOT_OUTPUT_RE = re.compile(r"^Output:\s*(\{.*\})\s*$")
_FEW_SHOT_TICKET_RE = re.compile(r"^Ticket:\s*(.+?)\s*$")


def extract_few_shot_examples(prompt: str) -> list[FewShotExample]:
    """Extract six simple `Ticket:` / `Output:` worked examples without inventing text."""
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    examples: list[FewShotExample] = []
    lines = prompt.splitlines()
    for index, line in enumerate(lines):
        ticket_match = _FEW_SHOT_TICKET_RE.match(line.strip())
        if not ticket_match:
            continue
        output_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
        output_match = _FEW_SHOT_OUTPUT_RE.match(output_line)
        if not output_match:
            raise InvalidTriageOutputError("worked example Ticket must be followed by Output JSON")
        output_json = output_match.group(1)
        category = parse_ticket_output(output_json)
        examples.append(FewShotExample(text=ticket_match.group(1), category=category))
    return examples


def assert_few_shot_disjoint(prompt: str, evaluation_texts: Iterable[str]) -> list[FewShotExample]:
    """Assert six real-format worked examples, one per category, exact-text disjoint."""
    examples = extract_few_shot_examples(prompt)
    if len(examples) != len(ALLOWED_LABELS):
        raise AssertionError(f"expected six worked examples; got {len(examples)}")
    if len({example.text for example in examples}) != len(examples):
        raise AssertionError("few-shot example texts must be distinct")
    if {example.category for example in examples} != set(ALLOWED_LABELS):
        raise AssertionError("few-shot examples must cover exactly one per category")
    for example in examples:
        if example.category not in ALLOWED_LABELS:
            raise AssertionError(f"invalid few-shot label {example.category!r}")

    evaluation_text_set = {str(value) for value in evaluation_texts}
    overlap = {example.text for example in examples} & evaluation_text_set
    if overlap:
        raise AssertionError(f"few-shot examples occur in evaluation sample: {sorted(overlap)}")
    return examples


def compute_metrics(actual: Sequence[str], predicted: Sequence[str | None]) -> dict[str, Any]:
    """Accuracy, invalid rate, per-class precision/recall + fixed-order 6x6 matrix."""
    if len(actual) != len(predicted):
        raise ValueError("actual + predicted must have equal length")
    for label in actual:
        if label not in ALLOWED_LABELS:
            raise ValueError(f"actual label not permitted: {label!r}")

    label_to_index = {label: index for index, label in enumerate(ALLOWED_LABELS)}
    size = len(ALLOWED_LABELS)
    confusion = [[0 for _ in range(size)] for _ in range(size)]
    actual_totals = {label: 0 for label in ALLOWED_LABELS}
    predicted_totals = {label: 0 for label in ALLOWED_LABELS}
    correct = 0
    invalid_output_count = 0

    for actual_label, predicted_label in zip(actual, predicted):
        actual_totals[actual_label] += 1
        if actual_label == predicted_label:
            correct += 1
        if not isinstance(predicted_label, str) or predicted_label not in label_to_index:
            invalid_output_count += 1
            continue
        confusion[label_to_index[actual_label]][label_to_index[predicted_label]] += 1
        predicted_totals[predicted_label] += 1

    n_examples = len(actual)
    per_class: dict[str, dict[str, float]] = {}
    for label in ALLOWED_LABELS:
        index = label_to_index[label]
        true_positive = confusion[index][index]
        precision_denominator = predicted_totals[label]
        recall_denominator = actual_totals[label]
        per_class[label] = {
            "precision": true_positive / precision_denominator if precision_denominator else 0.0,
            "recall": true_positive / recall_denominator if recall_denominator else 0.0,
        }

    return {
        "n_examples": n_examples,
        "accuracy": correct / n_examples if n_examples else 0.0,
        "invalid_output_count": invalid_output_count,
        "invalid_output_rate": invalid_output_count / n_examples if n_examples else 0.0,
        "labels": list(ALLOWED_LABELS),
        "label_order": list(ALLOWED_LABELS),
        "confusion_matrix": confusion,
        "matrix": confusion,
        "per_class": per_class,
        "precision": {label: per_class[label]["precision"] for label in ALLOWED_LABELS},
        "recall": {label: per_class[label]["recall"] for label in ALLOWED_LABELS},
        "per_class_precision": {label: per_class[label]["precision"] for label in ALLOWED_LABELS},
        "per_class_recall": {label: per_class[label]["recall"] for label in ALLOWED_LABELS},
    }


def evaluate_triage(
    tickets: Any,
    prompt: str,
    classifier: Callable[[str, str], str] = classify_ticket,
) -> dict[str, Any]:
    """Evaluate a pandas ticket frame; ground truth is used only for scoring."""
    actual: list[str] = []
    predicted: list[str | None] = []
    invalid_output_count = 0

    for row in tickets.itertuples(index=False):
        text = str(getattr(row, "text"))
        actual_label = str(getattr(row, "category"))
        if actual_label not in ALLOWED_LABELS:
            raise ValueError(f"invalid ground-truth category {actual_label!r}")
        try:
            output = classifier(text, prompt)
            if not isinstance(output, str) or output not in ALLOWED_LABELS:
                raise InvalidTriageOutputError(f"invalid classifier output {output!r}")
            predicted_label: str | None = output
        except InvalidTriageOutputError:
            invalid_output_count += 1
            predicted_label = None
        actual.append(actual_label)
        predicted.append(predicted_label)

    metrics = compute_metrics(actual, predicted)
    # `compute_metrics` sees invalid outputs converted to `None`; keep explicit evaluation count too.
    metrics["invalid_output_count"] = invalid_output_count
    metrics["invalid_output_rate"] = invalid_output_count / len(actual) if actual else 0.0
    metrics["actual"] = actual
    metrics["predicted"] = predicted
    metrics["predictions"] = predicted
    return metrics


def confusion_matrix_markdown(metrics: dict[str, Any]) -> str:
    """Render complete fixed-order 6x6 Markdown confusion matrix."""
    labels = list(metrics.get("label_order", ALLOWED_LABELS))
    matrix = metrics["confusion_matrix"]
    if len(labels) != len(ALLOWED_LABELS) or labels != list(ALLOWED_LABELS):
        raise ValueError("confusion matrix labels must match fixed ALLOWED_LABELS order")
    if len(matrix) != len(ALLOWED_LABELS) or any(len(row) != len(ALLOWED_LABELS) for row in matrix):
        raise ValueError("confusion matrix must be 6x6")

    header = "| actual \\ predicted | " + " | ".join(labels) + " |"
    separator = "|---|" + "|".join(["---:"] * len(labels)) + "|"
    rows = []
    for label, row in zip(labels, matrix):
        rows.append("| " + label + " | " + " | ".join(str(int(value)) for value in row) + " |")
    return "\n".join([header, separator, *rows])


def per_class_markdown(metrics: dict[str, Any]) -> str:
    """Render per-class precision/recall in fixed documented order."""
    rows = ["| category | precision | recall |", "|---|---:|---:|"]
    for label in ALLOWED_LABELS:
        values = metrics["per_class"][label]
        rows.append(f"| {label} | {values['precision']:.6f} | {values['recall']:.6f} |")
    return "\n".join(rows)


def metrics_markdown(metrics: dict[str, Any]) -> str:
    """Accuracy + invalid rate + per-class + confusion for one prompt evaluation."""
    invalid_count = int(metrics["invalid_output_count"])
    return "\n".join(
        [
            f"- **Accuracy:** {metrics['accuracy']:.6f}",
            f"- **Invalid-output rate:** {metrics['invalid_output_rate']:.6f} ({invalid_count}/{metrics['n_examples']})",
            "",
            "**Per-class precision and recall:**",
            "",
            per_class_markdown(metrics),
            "",
            "**Complete 6×6 confusion matrix** (rows = actual; columns = predicted; fixed label order above):",
            "",
            confusion_matrix_markdown(metrics),
        ]
    )
