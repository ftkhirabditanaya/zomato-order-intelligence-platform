"""Focused D1 tests: prompts, strict output, metrics, disjointness, reproducibility."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import app.triage as triage
from app.triage import (
    ALLOWED_LABELS,
    CATEGORY_KEY,
    InvalidTriageOutputError,
    assert_few_shot_disjoint,
    classify_ticket,
    compute_metrics,
    confusion_matrix_markdown,
    evaluate_triage,
    extract_few_shot_examples,
    parse_ticket_output,
)
from scripts.partD_d1_triage import _few_shot_source_and_disjointness, evaluate_d1, render_d1_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = PROJECT_ROOT / "prompts"
DATA = PROJECT_ROOT / "data"
EXPECTED_LABELS = (
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
)
PERMITTED_LABELS = EXPECTED_LABELS


def actual_tickets() -> pd.DataFrame:
    return pd.read_csv(DATA / "tickets.csv").reset_index(drop=True)


def evaluation_sample() -> pd.DataFrame:
    return actual_tickets().sample(100, random_state=42).copy()


def zero_shot_prompt() -> str:
    return (PROMPTS / "triage_zero_shot.txt").read_text(encoding="utf-8")


def few_shot_prompt() -> str:
    return (PROMPTS / "triage_few_shot.txt").read_text(encoding="utf-8")


# ---------- prompts + exactly six permitted labels ----------

def test_allowed_labels_exactly_six_in_fixed_documented_order() -> None:
    assert ALLOWED_LABELS == EXPECTED_LABELS == PERMITTED_LABELS
    assert len(ALLOWED_LABELS) == len(set(ALLOWED_LABELS)) == 6
    assert CATEGORY_KEY == "category"


@pytest.mark.parametrize("label", EXPECTED_LABELS)
def test_correct_json_parsing_for_every_permitted_label(label: str) -> None:
    output = json.dumps({"category": label})
    assert parse_ticket_output(output) == label
    # Direct validation of generated valid output does not involve keyword accuracy.
    assert parse_ticket_output(" \n" + output + "\t") == label


def test_correct_json_parsing_valid_output_from_classify_ticket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(triage, "_generate_completion", lambda text, prompt: '{"category":"refund"}')
    assert classify_ticket("anything", zero_shot_prompt()) == "refund"


@pytest.mark.parametrize(
    "output",
    [
        "",
        " ",
        "not json",
        "{",
        "[]",
        "null",
        "true",
        "1",
        '"refund"',
        '```json\n{"category":"refund"}\n```',
        '{"category":"refund"} extra',
        '{"category":"refund"}\n{}',
        '{"category":}',
        '{"category":"refund",}',
    ],
)
def test_invalid_json_is_explicit_error(output: str) -> None:
    with pytest.raises(InvalidTriageOutputError, match="malformed JSON|must be an object|exactly one key"):
        parse_ticket_output(output)


@pytest.mark.parametrize("output", [{}, {"extra": "refund"}, {"Category": "refund"}, {"categoryx": "refund"}])
def test_missing_category_key_is_explicit_error(output: dict[str, str]) -> None:
    with pytest.raises(InvalidTriageOutputError, match="missing key `category`"):
        parse_ticket_output(json.dumps(output))


@pytest.mark.parametrize(
    "output",
    [
        {"category": "refund", "extra": "x"},
        {"category": "refund", "reason": "x"},
        {"category": "refund", "Category": "refund"},
        {"category": "refund", "category ": "refund"},
        {"category": "refund", "": ""},
    ],
)
def test_extra_json_keys_are_explicit_error(output: dict[str, str]) -> None:
    with pytest.raises(InvalidTriageOutputError, match="extra keys"):
        parse_ticket_output(json.dumps(output))


def test_duplicate_category_key_is_rejected() -> None:
    with pytest.raises(InvalidTriageOutputError, match="duplicate JSON key"):
        parse_ticket_output('{"category":"refund","category":"account"}')


@pytest.mark.parametrize(
    "value",
    [
        "",
        "Refund",
        "REFUND",
        "refund ",
        " refund",
        "refund\n",
        "unknown",
        "delivery",
        "wrong_item ",
        "account_extra",
        "1",
        None,
        1,
        1.5,
        True,
        ["refund"],
        {"category": "refund"},
    ],
)
def test_invalid_category_is_explicit_error_never_coerced(value: object) -> None:
    with pytest.raises(InvalidTriageOutputError, match="invalid category|must be a string"):
        parse_ticket_output(json.dumps({"category": value}))


@pytest.mark.parametrize(
    "bad_output",
    [
        "",
        "{",
        "not json",
        "{}",
        '{"category":"refund","extra":1}',
        '{"category":"not-a-label"}',
        '{"category":""}',
        '{"category":null}',
        '{"category":"refund"} trailing',
        '{"category":"refund","category":"account"}',
    ],
)
def test_classify_ticket_rejects_invalid_output_and_does_not_map_to_valid(bad_output: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(triage, "_generate_completion", lambda text, prompt: bad_output)
    with pytest.raises(InvalidTriageOutputError):
        classify_ticket("ticket", zero_shot_prompt())


def test_classify_ticket_missing_and_extra_keys_and_invalid_labels_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        '{"categoryx":"refund"}',
        '{"category":"refund","extra":"x"}',
        '{"category":"Refund"}',
        '{"category":"invalid"}',
    ]
    for output in cases:
        monkeypatch.setattr(triage, "_generate_completion", lambda text, prompt, output=output: output)
        with pytest.raises(InvalidTriageOutputError):
            classify_ticket("ticket", zero_shot_prompt())


@pytest.mark.parametrize("name", ["triage_zero_shot.txt", "triage_few_shot.txt"])
def test_prompt_templates_have_role_task_all_six_labels_exactly_one_and_json_category(name: str) -> None:
    prompt = (PROMPTS / name).read_text(encoding="utf-8")
    assert prompt.strip()
    lower = prompt.casefold()
    assert "role:" in lower and "you are" in lower
    assert "classification task:" in lower and "classify" in lower
    for label in EXPECTED_LABELS:
        assert label in prompt
    assert "return exactly one permitted label" in lower
    assert "exactly one" in lower
    assert "json" in lower and CATEGORY_KEY in prompt
    assert "extra keys" in lower and "explanation" in lower
    assert "malformed" not in lower  # no fabricated output; invalid outputs are simply rejected by code
    if name == "triage_few_shot.txt":
        assert "six worked examples" in lower


# ---------- deterministic stub + evaluation + few-shot disjointness ----------

def test_classify_ticket_deterministic_and_stable_interface() -> None:
    prompt = few_shot_prompt()
    text = "I want my money back please help"
    outputs = [classify_ticket(text, prompt) for _ in range(10)]
    assert outputs == ["refund"] * 10
    assert classify_ticket(text, prompt) == classify_ticket(text, prompt)
    assert classify_ticket(text, zero_shot_prompt()) == classify_ticket(text, prompt)
    assert outputs[0] in ALLOWED_LABELS
    with pytest.raises(TypeError):classify_ticket(None, prompt)  # type: ignore[arg-type]
    with pytest.raises(ValueError):classify_ticket("x", "")


def test_exact_100_ticket_sample_and_reproducibility_and_immutability() -> None:
    tickets = actual_tickets(); before = tickets.copy(deep=True)
    evaluation = tickets.sample(100, random_state=42)
    again = tickets.sample(100, random_state=42)
    assert len(evaluation) == 100
    assert len(tickets) == 600
    pd.testing.assert_frame_equal(evaluation, again)
    pd.testing.assert_frame_equal(tickets, before)
    # Exact pandas call; random_state=42; no stratification; ticket_id not consulted.
    sampled = tickets.sample(100, random_state=42)
    pd.testing.assert_frame_equal(evaluation, sampled)


def test_few_shot_six_real_worked_examples_one_per_category() -> None:
    prompt = few_shot_prompt()
    examples = extract_few_shot_examples(prompt)
    assert len(examples) == 6
    assert {example.category for example in examples} == set(EXPECTED_LABELS)
    assert len({example.text for example in examples}) == 6
    assert {example.category for example in examples}.issubset(set(EXPECTED_LABELS))
    assert len(examples) == len(EXPECTED_LABELS)

    source_pairs = {(str(row.text), str(row.category)) for row in actual_tickets().itertuples(index=False)}
    for example in examples:
        assert (example.text, example.category) in source_pairs
        assert example.category in EXPECTED_LABELS
        assert example.text.strip() == example.text
        assert example.text


def test_few_shot_outputs_are_json_one_key_category_and_permitted() -> None:
    examples = extract_few_shot_examples(few_shot_prompt())
    # Reconstruct each original output in order; output key + value already strictly parsed.
    for example in examples:
        raw_output = json.dumps({"category": example.category})
        parsed = json.loads(raw_output)
        assert set(parsed.keys()) == {"category"}
        assert parsed["category"] in EXPECTED_LABELS
        assert parse_ticket_output(raw_output) == example.category


def test_few_shot_examples_exact_text_disjoint_from_100_evaluation_not_ticket_id() -> None:
    evaluation = evaluation_sample(); evaluation_texts = set(evaluation["text"].astype(str))
    examples = assert_few_shot_disjoint(few_shot_prompt(), evaluation_texts)
    assert len(examples) == 6
    example_texts = {example.text for example in examples}
    assert example_texts.isdisjoint(evaluation_texts)
    assert not (example_texts & evaluation_texts)

    overlap_text = examples[0].text
    with pytest.raises(AssertionError,match="occur in evaluation"):
        assert_few_shot_disjoint(few_shot_prompt(), evaluation_texts | {overlap_text})

    # Same text on a different/unknown ticket ID is still disjoint only by text; script checks text not IDs.
    source = actual_tickets(); source_row = source[source["text"].eq(overlap_text)].iloc[0]
    other_id_same_text = pd.concat([evaluation, source_row.to_frame().T],ignore_index=True)
    other_id_same_text.loc[other_id_same_text.index[-1],"ticket_id"]=-999
    # Text set alone controls disjointness; source ticket ID is not used.
    with pytest.raises(AssertionError):
        assert_few_shot_disjoint(few_shot_prompt(),set(other_id_same_text["text"].astype(str)))


def test_all_six_categories_have_valid_unused_examples_and_script_checks_source_and_availability() -> None:
    evaluation = evaluation_sample(); evaluation_texts = set(evaluation["text"].astype(str)); tickets = actual_tickets(); before=tickets.copy(deep=True)
    examples = _few_shot_source_and_disjointness(tickets,evaluation_texts,few_shot_prompt())
    assert len(examples) == 6
    unused = tickets[~tickets["text"].astype(str).isin(evaluation_texts)].copy()
    available = unused.drop_duplicates(["category","text"]).groupby("category").size()
    for label in EXPECTED_LABELS:
        assert int(available.get(label,0)) >= 11
        assert int(available.get(label,0)) >= 1
        # Script checks at least one here; printed acceptance separately checks at least 11; evaluate_d1 checks 11.
    pd.testing.assert_frame_equal(tickets,before)

    result = evaluate_d1()
    for label in EXPECTED_LABELS:
        assert result["unused_distinct_counts"][label] >= 11


def test_both_zero_shot_and_few_shot_prompt_evaluation_paths() -> None:
    evaluation = evaluation_sample(); before = evaluation.copy(deep=True); evaluation_texts=set(evaluation["text"].astype(str))
    # Verify few-shot disjointness against actual evaluation before calling either path.
    assert_few_shot_disjoint(few_shot_prompt(),evaluation_texts)
    zero = evaluate_triage(evaluation.copy(deep=True),zero_shot_prompt())
    few = evaluate_triage(evaluation.copy(deep=True),few_shot_prompt())
    for result in [zero,few]:
        assert result["n_examples"] == 100
        assert len(result["actual"]) == len(result["predicted"]) == 100
        assert result["actual"] == evaluation["category"].tolist()
        assert result["labels"] == list(EXPECTED_LABELS)
        assert result["invalid_output_rate"] >= 0
    pd.testing.assert_frame_equal(evaluation,before)
    assert [x for x in zero["predicted"]] == [x for x in few["predicted"]]  # disclosed stub depends on text only
    assert zero["actual"] == few["actual"]


def test_evaluate_d1_runs_same_100_sample_both_prompts_and_reproducibility() -> None:
    tickets_before = actual_tickets(); original=tickets_before.copy(deep=True); expected_eval = original.sample(100,random_state=42).copy(); expected_eval_before=expected_eval.copy(deep=True)
    first=evaluate_d1(); second=evaluate_d1();pd.testing.assert_frame_equal(actual_tickets(),original);pd.testing.assert_frame_equal(expected_eval,expected_eval_before)
    assert len(first["evaluation"])==100
    pd.testing.assert_frame_equal(first["evaluation"].reset_index(drop=True),expected_eval.reset_index(drop=True))
    pd.testing.assert_frame_equal(first["evaluation"].reset_index(drop=True),second["evaluation"].reset_index(drop=True))
    for key in ["accuracy","invalid_output_rate","invalid_output_count","confusion_matrix","per_class","predicted"]:
        assert first["zero_shot"][key] == second["zero_shot"][key]
        assert first["few_shot"][key] == second["few_shot"][key]
    assert first["zero_shot"] == first["few_shot"]
    assert first["zero_shot"]["actual"] == first["few_shot"]["actual"]
    assert first["zero_shot"]["predicted"] == first["few_shot"]["predicted"]
    assert first["few_shot_comparison"]
    report=render_d1_report();assert report.count("### Zero-shot results")==1 and report.count("### Few-shot results")==1


# ---------- invalid-output counting ----------

def test_invalid_output_counting_and_accuracy_with_invalid_and_malformed_outputs() -> None:
    evaluation=pd.DataFrame({
        "text":["a","b","c","d"],
        "category":["account","refund","food_quality","wrong_item"],
    })
    outputs=iter(["account","{malformed","refund","wrong_item"])
    def invalid_outputs(text: str,prompt: str)->str:
        return next(outputs)
    result=evaluate_triage(evaluation,zero_shot_prompt(),invalid_outputs)
    assert result["n_examples"]==4
    assert result["invalid_output_count"]==1
    assert result["invalid_output_rate"]==.25
    assert result["accuracy"]==.5
    assert result["predicted"]==["account",None,"refund","wrong_item"]


def test_invalid_output_returned_value_is_not_mapped_to_valid_category() -> None:
    evaluation=pd.DataFrame({"text":["x"],"category":["refund"]})
    for bad in ["", "{", "{}", '{"category":"bad"}', '{"category":"refund","x":1}', "refund ", None, 1, [], {}]:
        def bad_classifier(text: str,prompt: str,bad: object=bad)->str:
            return bad  # type: ignore[return-value]
        result=evaluate_triage(evaluation,zero_shot_prompt(),bad_classifier)  # type: ignore[arg-type]
        assert result["invalid_output_count"]==1
        assert result["invalid_output_rate"]==1
        assert result["accuracy"]==0
        assert result["predicted"]==[None]


def test_invalid_output_exception_is_counted_as_error_not_valid_category() -> None:
    evaluation=pd.DataFrame({"text":["x","y"],"category":["refund","account"]})
    calls={"n":0}
    def raises_invalid(text: str,prompt: str)->str:
        calls["n"] += 1
        raise InvalidTriageOutputError("malformed JSON" if calls["n"]==1 else "extra keys")
    result=evaluate_triage(evaluation,zero_shot_prompt(),raises_invalid)
    assert result["invalid_output_count"]==2 and result["invalid_output_rate"]==1 and result["accuracy"]==0
    assert result["predicted"]==[None,None]


def test_compute_metrics_counts_invalid_without_seventh_label() -> None:
    result=compute_metrics(["account"],["not-a-label"])
    assert result["invalid_output_count"]==1 and result["invalid_output_rate"]==1
    assert result["accuracy"]==0
    assert len(result["confusion_matrix"])==6 and all(len(row)==6 for row in result["confusion_matrix"])
    assert sum(sum(row) for row in result["confusion_matrix"])==0
    assert result["confusion_matrix"][0][0]==0
    assert set(result["labels"])==set(EXPECTED_LABELS) and len(result["labels"])==6


# ---------- metrics + confusion + zero division ----------

def test_confusion_matrix_dimensions_and_fixed_label_ordering() -> None:
    result=compute_metrics(["account"],["account"]);matrix=result["confusion_matrix"]
    assert result["labels"] == list(EXPECTED_LABELS)
    assert result["label_order"] == list(EXPECTED_LABELS)
    assert len(matrix)==6 and all(len(row)==6 for row in matrix)
    assert matrix[0][0]==1 and sum(sum(row) for row in matrix)==1
    assert matrix[1:] == [[0]*6 for _ in range(5)]

    rendered=confusion_matrix_markdown(result);lines=rendered.splitlines()
    header=lines[0]
    for label in EXPECTED_LABELS:assert label in header
    row_labels=[line.split("|")[1].strip() for line in lines if line.startswith("| ")][1:]
    assert row_labels == list(EXPECTED_LABELS)
    column_header=lines[0]; assert [part.strip() for part in column_header.strip("|").split("|")][1:] == list(EXPECTED_LABELS)
    assert len(lines)==2+6


def test_confusion_matrix_actual_predicted_cells_and_complete_labels() -> None:
    actual=["account","account","refund","refund","wrong_item"]
    predicted=["account","refund","refund","refund","account"]
    result=compute_metrics(actual,predicted);matrix=result["confusion_matrix"];i={label:n for n,label in enumerate(EXPECTED_LABELS)}
    assert matrix[i["account"]][i["account"]]==1
    assert matrix[i["account"]][i["refund"]]==1
    assert matrix[i["refund"]][i["refund"]]==2
    assert matrix[i["wrong_item"]][i["account"]]==1
    assert sum(sum(row) for row in matrix)==len(actual)
    assert result["confusion_matrix"][i["food_quality"]]==[0]*6
    rendered=confusion_matrix_markdown(result);assert all(label in rendered for label in EXPECTED_LABELS)


def test_correct_metric_calculations_precision_recall_accuracy_and_invalid() -> None:
    actual=["account","account","refund","refund"]
    predicted=["account","refund","refund","food_quality"]
    result=compute_metrics(actual,predicted);per=result["per_class"]
    assert result["accuracy"]==pytest.approx(.5)
    assert result["invalid_output_count"]==0 and result["invalid_output_rate"]==0
    assert per["account"]["precision"]==pytest.approx(1.0)
    assert per["account"]["recall"]==pytest.approx(.5)
    assert per["refund"]["precision"]==pytest.approx(.5)
    assert per["refund"]["recall"]==pytest.approx(.5)
    for label in EXPECTED_LABELS:
        if label not in {"account","refund"}:
            assert per[label]["precision"]==0 and per[label]["recall"]==0
    assert result["precision"]["account"]==per["account"]["precision"]
    assert result["recall"]["refund"]==per["refund"]["recall"]


def test_metric_calculations_manual_cross_check() -> None:
    actual=["account","account","refund","refund","food_quality"]
    predicted=["account","food_quality","refund","account","food_quality"]
    result=compute_metrics(actual,predicted);matrix=result["confusion_matrix"];i={label:n for n,label in enumerate(EXPECTED_LABELS)}
    for label in EXPECTED_LABELS:
        k=i[label];tp=matrix[k][k];fp=sum(matrix[row][k] for row in range(6))-tp;fn=sum(matrix[k][col] for col in range(6))-tp
        precision=tp/(tp+fp) if tp+fp else 0;recall=tp/(tp+fn) if tp+fn else 0
        assert result["per_class"][label]["precision"]==pytest.approx(precision)
        assert result["per_class"][label]["recall"]==pytest.approx(recall)
    assert result["accuracy"]==pytest.approx(sum(matrix[k][k] for k in range(6))/sum(sum(row) for row in matrix))


def test_zero_division_cases_return_zero_not_nan_or_errors() -> None:
    empty=compute_metrics([],[])
    assert empty["accuracy"]==0 and empty["invalid_output_rate"]==0
    assert empty["confusion_matrix"]==[[0]*6 for _ in range(6)]
    assert all(values=={"precision":0.0,"recall":0.0} for values in empty["per_class"].values())

    only_account=compute_metrics(["account"],["account"]);per=only_account["per_class"]
    assert per["account"]["precision"]==1 and per["account"]["recall"]==1
    for label in EXPECTED_LABELS[1:]:
        assert per[label]["precision"]==0 and per[label]["recall"]==0

    no_predicted_label=compute_metrics(["account"],["refund"]);per=no_predicted_label["per_class"]
    assert per["account"]["precision"]==0 and per["account"]["recall"]==0
    assert per["refund"]["precision"]==0 and per["refund"]["recall"]==0
    assert no_predicted_label["accuracy"]==0
    assert no_predicted_label["invalid_output_rate"]==0

    with pytest.raises(ValueError):compute_metrics(["account"],[])
    with pytest.raises(ValueError):compute_metrics(["bad"],["account"])
