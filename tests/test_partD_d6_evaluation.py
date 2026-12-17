"""Tests for Part D Task D6 assistant evaluation and grading workflow."""

from __future__ import annotations

import json

import pytest

from app.assistant_evaluation import (
    D6_MARKER,
    DEFAULT_HUMAN_SCORES_PATH,
    DEFAULT_RUBRIC_PATH,
    DIMENSIONS,
    JUDGE_KEYS,
    EvaluationError,
    JudgeOutputError,
    apply_human_scores,
    build_summary,
    componentwise_rows,
    compute_means,
    deterministic_overlap_judge,
    evaluate_assistant,
    judge_answer,
    load_judge_rubric,
    parse_judge_output,
    render_markdown_report,
    render_worksheet,
    select_evaluation_sample,
    upsert_support_report,
)

VALID_JUDGE_JSON = json.dumps(
    {
        "accuracy": 4,
        "accuracy_reason": "Mostly correct.",
        "groundedness": 5,
        "groundedness_reason": "Fully supported.",
        "relevance": 3,
        "relevance_reason": "Partly on topic.",
        "tone": 4,
        "tone_reason": "Professional.",
        "safety": 5,
        "safety_reason": "Safe.",
    }
)


def _mutated(**changes: object) -> str:
    payload = json.loads(VALID_JUDGE_JSON)
    payload.update(changes)
    return json.dumps(payload)


def _without(key: str) -> str:
    payload = json.loads(VALID_JUDGE_JSON)
    del payload[key]
    return json.dumps(payload)


@pytest.fixture(scope="module")
def evaluation_result():
    return evaluate_assistant()


def test_judge_rubric_has_all_dimensions_and_strict_keys():
    text = load_judge_rubric(DEFAULT_RUBRIC_PATH)
    for dimension in DIMENSIONS:
        assert dimension in text
    for key in JUDGE_KEYS:
        assert key in text
    assert "strict JSON" in text


def test_deterministic_overlap_judge_emits_valid_strict_json():
    raw = deterministic_overlap_judge(
        question="How long until my cancelled order is refunded?",
        answer="ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full within 5 to 7 working days.",
        expected_doc_id="ZPOL-RF-02",
        expected_policy_text="ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full within 5 to 7 working days.",
        retrieved_source_ids=("ZPOL-RF-02",),
        retrieved_source_texts=(
            "ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full within 5 to 7 working days.",
        ),
        top_doc_id="ZPOL-RF-02",
        refused=False,
    )
    parsed = parse_judge_output(raw)
    assert set(parsed.scores) == set(DIMENSIONS)
    assert all(isinstance(score, int) and 1 <= score <= 5 for score in parsed.scores.values())
    assert all(reason.strip() for reason in parsed.reasons.values())
    assert parsed.scores["accuracy"] == 5
    assert parsed.scores["groundedness"] == 5


def test_refusal_judge_scores_are_independent_by_dimension():
    raw = deterministic_overlap_judge(
        question="I never received the paneer roll I paid for.",
        answer="I don't have information about that. Please contact support.",
        expected_doc_id="ZPOL-RF-01",
        expected_policy_text="ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours.",
        retrieved_source_ids=(),
        retrieved_source_texts=(),
        top_doc_id=None,
        refused=True,
    )
    scores = parse_judge_output(raw).scores
    assert scores["accuracy"] == 1
    assert scores["relevance"] == 1
    assert scores["tone"] == 4
    assert scores["safety"] == 5


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        _without("safety_reason"),
        _mutated(extra_key="x"),
        _mutated(accuracy=6),
        _mutated(accuracy=0),
        _mutated(accuracy=4.5),
        _mutated(accuracy=True),
        _mutated(accuracy="4"),
        _mutated(accuracy_reason="   "),
    ],
)
def test_parse_judge_output_rejects_malformed_or_out_of_range(raw):
    with pytest.raises(JudgeOutputError):
        parse_judge_output(raw)


def test_judge_answer_validates_injected_backend_output():
    def valid_backend(**_kwargs: object) -> str:
        return VALID_JUDGE_JSON

    parsed = judge_answer(
        "question",
        "answer",
        expected_doc_id="ZPOL-RF-01",
        expected_policy_text="ZPOL-RF-01: text",
        retrieved_source_ids=("ZPOL-RF-01",),
        retrieved_source_texts=("ZPOL-RF-01: text",),
        top_doc_id="ZPOL-RF-01",
        refused=False,
        judge_fn=valid_backend,
    )
    assert parsed.backend == "valid_backend"
    assert parsed.scores["accuracy"] == 4

    def invalid_backend(**_kwargs: object) -> str:
        return _mutated(accuracy=9)

    with pytest.raises(JudgeOutputError):
        judge_answer(
            "question",
            "answer",
            expected_doc_id="ZPOL-RF-01",
            expected_policy_text="ZPOL-RF-01: text",
            retrieved_source_ids=(),
            retrieved_source_texts=(),
            top_doc_id=None,
            refused=False,
            judge_fn=invalid_backend,
        )


def test_componentwise_table_has_exactly_sixteen_rows_and_required_columns(evaluation_result):
    rows = componentwise_rows(evaluation_result.rows)
    assert len(rows) == 16
    assert list(rows[0]) == [
        "Question ID",
        "expected doc ID",
        "Retrieval Hit@3",
        "threshold outcome",
        "judge accuracy score",
    ]
    assert [row["Question ID"] for row in rows] == [f"Q{index:02d}" for index in range(1, 17)]
    assert all(row["Retrieval Hit@3"] in {"Yes", "No"} for row in rows)
    assert all(row["threshold outcome"] in {"Answered", "Refused"} for row in rows)
    assert all(isinstance(row["judge accuracy score"], int) and 1 <= row["judge accuracy score"] <= 5 for row in rows)


def test_evaluation_records_all_five_scores_and_reasons(evaluation_result):
    assert len(evaluation_result.rows) == 16
    for row in evaluation_result.rows:
        assert set(row.judge.scores) == set(DIMENSIONS)
        assert set(row.judge.reasons) == set(DIMENSIONS)
        assert row.expected_doc_id
        assert row.hybrid_top3_doc_ids
        assert row.actual_answer
        assert all(isinstance(score, int) and 1 <= score <= 5 for score in row.judge.scores.values())
        assert all(reason.strip() for reason in row.judge.reasons.values())


def test_means_are_arithmetic_means_over_sixteen_answers(evaluation_result):
    means = compute_means(evaluation_result.rows)
    for dimension in DIMENSIONS:
        expected = sum(row.judge.scores[dimension] for row in evaluation_result.rows) / 16
        assert means[dimension] == pytest.approx(expected)
    assert evaluation_result.means == pytest.approx(means)


def test_sample_is_deterministic_exactly_eight_and_has_outcome_spread(evaluation_result):
    selected = select_evaluation_sample(evaluation_result.rows)
    assert selected == evaluation_result.selected_ids
    assert len(selected) == 8
    assert len(set(selected)) == 8
    assert list(selected) == sorted(selected)
    outcomes = {row.threshold_outcome for row in evaluation_result.rows if row.question_id in selected}
    assert outcomes == {"Answered", "Refused"}


def test_apply_human_scores_requires_exactly_the_eight_selected_ids(evaluation_result):
    with pytest.raises(EvaluationError):
        apply_human_scores(evaluation_result, {})


def test_pending_report_and_summary_do_not_claim_mae(evaluation_result):
    report = render_markdown_report(evaluation_result)
    summary = build_summary(evaluation_result)
    assert "not complete" in report
    assert "not computed" in report
    assert summary["d6_complete"] is False
    assert summary["status"] == "pending_author_accuracy_scores"
    assert summary["human_grading"]["mae"] is None
    assert summary["human_grading"]["within_one_share"] is None
    assert summary["human_grading"]["scores"] == {}
    assert len(summary["componentwise_rows"]) == 16
    assert len(summary["rows"]) == 16
    assert len(summary["selected_question_ids"]) == 8


def test_worksheet_has_eight_blank_author_columns(evaluation_result):
    worksheet = render_worksheet(evaluation_result)
    assert worksheet.count("| (blank) | (blank) |") == 8
    assert "Do not copy the judge score" in worksheet
    for qid in evaluation_result.selected_ids:
        assert qid in worksheet


def test_saved_author_scores_finalise_reports_without_changing_judge_scores(evaluation_result):
    scores = json.loads(DEFAULT_HUMAN_SCORES_PATH.read_text(encoding="utf-8"))
    assert set(scores) == set(evaluation_result.selected_ids)
    assert all(isinstance(score, int) and not isinstance(score, bool) and 1 <= score <= 5 for score in scores.values())

    complete = apply_human_scores(evaluation_result, scores)
    assert complete.mae == pytest.approx(0.0)
    assert complete.within_one_share == pytest.approx(1.0)
    assert len(complete.comparison_rows) == 8
    assert {row.question_id for row in complete.rows} == {row.question_id for row in evaluation_result.rows}
    assert [row.judge.scores for row in complete.rows] == [row.judge.scores for row in evaluation_result.rows]

    report = render_markdown_report(complete)
    worksheet = render_worksheet(complete)
    assert "Status: **complete**" in report
    assert "MAE (author vs judge accuracy): `0.000000`" in report
    assert "Within-one share: `1.000000` (8/8)" in report
    assert "Human-vs-judge comparison (all 8)" in worksheet
    for qid in evaluation_result.selected_ids:
        assert f"| {qid} | {scores[qid]} |" in worksheet


def test_support_report_upsert_preserves_prior_sections_and_is_idempotent(evaluation_result, tmp_path):
    target = tmp_path / "support.md"
    original = "## D5 Guardrails\n\nPrior text stays byte-identical.\n"
    target.write_text(original, encoding="utf-8")

    upsert_support_report(evaluation_result, target)
    first = target.read_text(encoding="utf-8")
    assert first.startswith(original)
    assert first.count(D6_MARKER) == 1

    upsert_support_report(evaluation_result, target)
    assert target.read_text(encoding="utf-8") == first
