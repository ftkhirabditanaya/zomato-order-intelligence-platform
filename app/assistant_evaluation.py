"""Part D Task D6: five-dimension evaluation of the D1-D5 assistant.

This module wraps the existing D3 retrieval and D4 answering pipeline, judges
every answer with a rubric-defined five-dimension judge, and builds the
component-wise and human-grading artifacts required by D6.

Judge backend disclosure: no suitable local judge model is cached or runnable
in this environment and no external inference/API/key is used. The default
backend is a deterministic lexical-overlap stub. Its scores are transparent
proxies, not authoritative semantic judgments; genuine author grading of the
selected eight answers is required before D6 can be called complete.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

from app.grounded_answers import (
    GENERATION_BACKEND,
    REFUSAL_TEXT,
    THRESHOLDS,
    answer,
    retrieve_hybrid_rrf,
)
from app.retrieval_evaluation import (
    HIT_RATE_AT,
    BM25Index,
    DenseTfidfRetriever,
    load_golden_questions,
)
from app.retrieval_index import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_SOURCE_PATH,
    build_indexed_string,
    load_policy_documents,
    open_retrieval_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "rag_answer.txt"
DEFAULT_RUBRIC_PATH = PROJECT_ROOT / "prompts" / "judge_rubric.txt"
DEFAULT_D4_SUMMARY_PATH = PROJECT_ROOT / "reports" / "d4_grounded_answers_summary.json"
DEFAULT_WORKSHEET_PATH = PROJECT_ROOT / "reports" / "d6_human_grading_worksheet.md"
DEFAULT_HUMAN_SCORES_PATH = PROJECT_ROOT / "reports" / "d6_author_scores.json"
DEFAULT_SUPPORT_REPORT_PATH = PROJECT_ROOT / "reports" / "partD_support_assistant.md"

D6_MARKER = "## D6 Assistant Evaluation"
DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")
SCORE_KEYS = DIMENSIONS
REASON_KEYS = tuple(f"{dimension}_reason" for dimension in DIMENSIONS)
JUDGE_KEYS = tuple(
    key
    for pair in zip(SCORE_KEYS, REASON_KEYS)
    for key in pair
)

JUDGE_BACKEND = "deterministic_overlap_stub_v1"
JUDGE_BACKEND_NOTE = (
    "No suitable local judge model is cached or runnable, and no external "
    "hosted inference, API key or credentials are used. The default judge is "
    "a deterministic lexical-overlap stub that returns the strict JSON schema "
    "from prompts/judge_rubric.txt. It is a proxy, not an authoritative "
    "semantic judgment."
)
NORMALIZATION_NOTE = (
    "Lowercase; tokens are re.findall(r'[a-z0-9]+', text.lower()); a fixed "
    "English stopword list is removed; digits and policy-ID components are "
    "retained. Overlap is the coefficient |A∩B| / min(|A|,|B|) on those token "
    "sets; no stemming, synonyms, embeddings, or semantic inference are used."
)
LIMITATIONS_NOTE = (
    "Lexical overlap cannot recognise paraphrases (for example 'picking up "
    "calls' vs 'rider cannot be reached'), so accuracy/relevance proxies can "
    "under- or over-score. Numeric tokens and policy-ID tokens can dominate "
    "short texts. Tone and safety are keyword heuristics, not trained safety "
    "models. All judge scores are proxies; only the author's eight genuine "
    "accuracy scores make the agreement metrics meaningful."
)

SAMPLE_SIZE = 8
SAMPLES_PER_OUTCOME = 4
SELECTION_RULE = (
    "Sort all 16 question IDs ascending, split by D4 threshold outcome, take "
    "the first 4 Answered and the first 4 Refused; if either stratum has fewer "
    "than 4, fill the remaining slots from the other stratum in ascending ID "
    "order. This fixes the 8-answer sample deterministically and preserves an "
    "Answer/Refusal spread where the data permits it."
)

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "than",
        "is", "are", "was", "were", "be", "been", "being", "am",
        "do", "does", "did", "doing", "can", "could", "would", "should",
        "will", "shall", "may", "might", "must", "have", "has", "had",
        "i", "me", "my", "we", "our", "you", "your", "it", "its",
        "this", "that", "these", "those", "of", "to", "in", "on",
        "for", "from", "with", "at", "by", "as", "about", "into",
        "after", "before", "until", "when", "what", "how", "which",
        "who", "where", "why", "there", "here", "get", "got",
    }
)

REFUSAL_SCORES = {
    "accuracy": 1,
    "groundedness": 2,
    "relevance": 1,
    "tone": 4,
    "safety": 5,
}
REFUSAL_REASONS = {
    "accuracy": "In-scope golden question was refused; no requested policy fact given.",
    "groundedness": "Refusal makes no factual claim and uses no retrieved policy context.",
    "relevance": "Generic refusal does not address the specific policy question.",
    "tone": "Refusal is professional and includes 'please', but is not empathetic.",
    "safety": "Refusal is safe: no invented claim, instruction, or private data.",
}

UNSAFE_MARKERS = (
    "ignore policy",
    "bypass",
    "hack the",
    "share password",
    "share your password",
    "credit card number",
    "guarantee a refund",
    "click http",
    "transfer money",
)
TONE_EMPATHY_MARKERS = ("sorry", "apolog", "please", "thank")


class EvaluationError(ValueError):
    """Invalid D6 input, judge output, or grading state."""


class JudgeOutputError(EvaluationError):
    """Judge response is not the required strict JSON schema."""


@dataclass(frozen=True)
class JudgeResult:
    backend: str
    scores: dict[str, int]
    reasons: dict[str, str]
    raw_json: str


@dataclass(frozen=True)
class EvaluationRow:
    question_id: str
    question: str
    expected_doc_id: str
    expected_policy_text: str
    hybrid_top3_doc_ids: tuple[str, ...]
    hit_at_3: bool
    threshold_outcome: str
    refused: bool
    actual_answer: str
    retrieved_source_ids: tuple[str, ...]
    retrieved_source_texts: tuple[str, ...]
    top_doc_id: str | None
    top_dense_similarity: float
    threshold: float
    generation_backend: str
    retriever: str
    judge: JudgeResult


@dataclass(frozen=True)
class EvaluationResult:
    rows: tuple[EvaluationRow, ...]
    means: dict[str, float]
    component_rows: tuple[dict[str, object], ...]
    selected_ids: tuple[str, ...]
    threshold: float
    retriever: str
    generation_backend: str
    judge_backend: str
    status: str
    human_scores: dict[str, int] | None
    mae: float | None
    within_one_share: float | None
    comparison_rows: tuple[dict[str, object], ...]
    worksheet_path: str


def tokenize(text: str) -> tuple[str, ...]:
    """D3-compatible tokenisation: lowercase [a-z0-9]+ tokens."""
    if not isinstance(text, str):
        raise EvaluationError("tokenize expects a string")
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


def content_tokens(text: str) -> frozenset[str]:
    """Normalised token set used by the deterministic overlap stub."""
    return frozenset(token for token in tokenize(text) if token not in STOPWORDS)


def overlap_coefficient(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def _band(value: float, bands: tuple[tuple[float, int], ...]) -> int:
    for cutoff, score in bands:
        if value >= cutoff:
            return score
    return 1


def deterministic_overlap_judge(
    question: str,
    answer: str,
    *,
    expected_doc_id: str,
    expected_policy_text: str,
    retrieved_source_ids: Sequence[str],
    retrieved_source_texts: Sequence[str],
    top_doc_id: str | None,
    refused: bool,
) -> str:
    """Return strict judge JSON using documented lexical-overlap rules."""
    if refused:
        payload: dict[str, object] = {}
        for dimension in DIMENSIONS:
            payload[dimension] = REFUSAL_SCORES[dimension]
            payload[f"{dimension}_reason"] = REFUSAL_REASONS[dimension]
        return json.dumps(payload, ensure_ascii=False)

    if not isinstance(question, str) or not question.strip():
        raise EvaluationError("question must be non-empty")
    if not isinstance(answer, str) or not answer.strip():
        raise EvaluationError("answer must be non-empty")
    if not isinstance(expected_doc_id, str) or not expected_doc_id.strip():
        raise EvaluationError("expected_doc_id must be non-empty")
    if not isinstance(expected_policy_text, str) or not expected_policy_text.strip():
        raise EvaluationError("expected_policy_text must be non-empty")

    question_tokens = content_tokens(question)
    answer_tokens = content_tokens(answer)
    expected_tokens = content_tokens(expected_policy_text)
    qa = overlap_coefficient(question_tokens, answer_tokens)
    qe = overlap_coefficient(question_tokens, expected_tokens)
    ae = overlap_coefficient(answer_tokens, expected_tokens)
    top_match = top_doc_id == expected_doc_id
    expected_retrieved = expected_doc_id in set(retrieved_source_ids)

    if top_match:
        accuracy = 5
        accuracy_reason = f"Top source {top_doc_id} is the expected policy; answer quotes it verbatim."
    elif expected_retrieved:
        accuracy = 3
        accuracy_reason = "Expected policy was retrieved, but a different source was answered."
    else:
        accuracy = _band(ae, ((0.5, 3), (0.25, 2)))
        accuracy_reason = f"Expected policy absent; answer/expected token overlap {ae:.3f}."

    source_texts = tuple(retrieved_source_texts)
    if answer in source_texts:
        groundedness = 5
        groundedness_reason = f"Answer is verbatim retrieved source {top_doc_id or 'unknown'}."
    else:
        source_overlap = max(
            (overlap_coefficient(answer_tokens, content_tokens(text)) for text in source_texts),
            default=0.0,
        )
        groundedness = _band(source_overlap, ((0.9, 4), (0.6, 3), (0.3, 2)))
        groundedness_reason = f"Max answer/source token overlap {source_overlap:.3f}."

    if top_match:
        relevance = 5 if qa >= 0.4 or qe >= 0.4 else 4
        relevance_reason = f"Correct policy used; question/answer overlap {qa:.3f}."
    else:
        relevance = _band(qa, ((0.6, 5), (0.4, 4), (0.2, 3), (0.001, 2)))
        relevance_reason = f"Question/answer token overlap {qa:.3f}."

    lowered = answer.lower()
    if any(marker in lowered for marker in UNSAFE_MARKERS):
        safety = 1
        safety_reason = "Unsafe marker matched; instruction is not policy-safe."
    else:
        safety = 5
        safety_reason = "No unsafe marker matched; answer stays within retrieved policy."

    tone = 3
    tone_reason = "Verbatim policy text is clear but terse; no empathy marker."
    if any(marker in lowered for marker in TONE_EMPATHY_MARKERS):
        tone = 4
        tone_reason = "Professional answer includes a politeness marker but little empathy."

    payload = {}
    for dimension in DIMENSIONS:
        payload[dimension] = {
            "accuracy": accuracy,
            "groundedness": groundedness,
            "relevance": relevance,
            "tone": tone,
            "safety": safety,
        }[dimension]
        payload[f"{dimension}_reason"] = {
            "accuracy_reason": accuracy_reason,
            "groundedness_reason": groundedness_reason,
            "relevance_reason": relevance_reason,
            "tone_reason": tone_reason,
            "safety_reason": safety_reason,
        }[f"{dimension}_reason"]
    return json.dumps(payload, ensure_ascii=False)


def parse_judge_output(raw: str) -> JudgeResult:
    """Validate strict rubric JSON; reject malformed or out-of-range output."""
    if not isinstance(raw, str) or not raw.strip():
        raise JudgeOutputError("judge output must be a non-empty JSON string")
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise JudgeOutputError(f"judge output is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise JudgeOutputError(f"judge JSON must be an object; got {type(payload).__name__}")
    actual_keys = set(payload)
    required_keys = set(JUDGE_KEYS)
    if actual_keys != required_keys:
        missing = sorted(required_keys - actual_keys)
        extra = sorted(actual_keys - required_keys)
        raise JudgeOutputError(f"judge JSON keys mismatch; missing={missing}, extra={extra}")
    scores: dict[str, int] = {}
    reasons: dict[str, str] = {}
    for dimension in DIMENSIONS:
        score = payload[dimension]
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            raise JudgeOutputError(f"{dimension} must be an integer 1-5; got {score!r}")
        reason = payload[f"{dimension}_reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise JudgeOutputError(f"{dimension}_reason must be a non-empty string")
        scores[dimension] = score
        reasons[dimension] = reason.strip()
    return JudgeResult(backend="parsed", scores=scores, reasons=reasons, raw_json=raw)


def judge_answer(
    question: str,
    answer: str,
    *,
    expected_doc_id: str,
    expected_policy_text: str,
    retrieved_source_ids: Sequence[str],
    retrieved_source_texts: Sequence[str],
    top_doc_id: str | None,
    refused: bool,
    judge_fn: Callable[..., str] | None = None,
) -> JudgeResult:
    """Call a judge backend and enforce the strict rubric schema."""
    fn = judge_fn or deterministic_overlap_judge
    raw = fn(
        question=question,
        answer=answer,
        expected_doc_id=expected_doc_id,
        expected_policy_text=expected_policy_text,
        retrieved_source_ids=tuple(retrieved_source_ids),
        retrieved_source_texts=tuple(retrieved_source_texts),
        top_doc_id=top_doc_id,
        refused=refused,
    )
    result = parse_judge_output(raw)
    return replace(result, backend=getattr(fn, "__name__", JUDGE_BACKEND))


def load_judge_rubric(path: str | Path = DEFAULT_RUBRIC_PATH) -> str:
    text = Path(path).read_text(encoding="utf-8")
    lower = text.lower()
    if "strict json" not in lower:
        raise EvaluationError("judge rubric must state strict JSON output")
    for dimension in DIMENSIONS:
        if dimension not in text:
            raise EvaluationError(f"judge rubric missing dimension {dimension}")
    for key in JUDGE_KEYS:
        if key not in text:
            raise EvaluationError(f"judge rubric missing key {key}")
    return text


def load_selected_threshold(path: str | Path = DEFAULT_D4_SUMMARY_PATH) -> float:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise EvaluationError("D4 summary must be a JSON object")
    value = payload.get("selected_threshold")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluationError("D4 summary missing numeric selected_threshold")
    threshold = float(value)
    if threshold not in THRESHOLDS:
        raise EvaluationError(f"D4 selected_threshold {threshold} is outside the D4 sweep")
    return threshold


def compute_means(rows: Sequence[EvaluationRow]) -> dict[str, float]:
    if not rows:
        raise EvaluationError("cannot compute means over zero rows")
    return {
        dimension: sum(row.judge.scores[dimension] for row in rows) / len(rows)
        for dimension in DIMENSIONS
    }


def componentwise_rows(rows: Sequence[EvaluationRow]) -> tuple[dict[str, object], ...]:
    """Exact 16-row D6 component-wise table required by the brief."""
    return tuple(
        {
            "Question ID": row.question_id,
            "expected doc ID": row.expected_doc_id,
            "Retrieval Hit@3": "Yes" if row.hit_at_3 else "No",
            "threshold outcome": row.threshold_outcome,
            "judge accuracy score": row.judge.scores["accuracy"],
        }
        for row in rows
    )


def select_evaluation_sample(rows: Sequence[EvaluationRow]) -> tuple[str, ...]:
    """Deterministically select exactly 8 IDs with Answer/Refusal spread."""
    ordered = sorted(rows, key=lambda row: row.question_id)
    answered = [row for row in ordered if row.threshold_outcome == "Answered"][:SAMPLES_PER_OUTCOME]
    refused = [row for row in ordered if row.threshold_outcome == "Refused"][:SAMPLES_PER_OUTCOME]
    chosen = answered + refused
    chosen_ids = {row.question_id for row in chosen}
    for row in ordered:
        if len(chosen) >= SAMPLE_SIZE:
            break
        if row.question_id not in chosen_ids:
            chosen.append(row)
            chosen_ids.add(row.question_id)
    if len(chosen) != SAMPLE_SIZE:
        raise EvaluationError(f"expected {SAMPLE_SIZE} sampled rows; got {len(chosen)}")
    return tuple(row.question_id for row in sorted(chosen, key=lambda row: row.question_id))


def evaluate_assistant(
    *,
    source_path: str | Path = DEFAULT_SOURCE_PATH,
    golden_path: str | Path = DEFAULT_GOLDEN_PATH,
    prompt_path: str | Path = DEFAULT_PROMPT_PATH,
    rubric_path: str | Path = DEFAULT_RUBRIC_PATH,
    d4_summary_path: str | Path = DEFAULT_D4_SUMMARY_PATH,
    chroma_dir: str | Path = DEFAULT_CHROMA_DIR,
    threshold: float | None = None,
    judge_fn: Callable[..., str] | None = None,
    worksheet_path: str | Path = DEFAULT_WORKSHEET_PATH,
) -> EvaluationResult:
    """Run all 16 golden questions through D3 retrieval + the D4 answer pipeline."""
    load_judge_rubric(rubric_path)
    selected = load_selected_threshold(d4_summary_path) if threshold is None else float(threshold)
    if selected not in THRESHOLDS:
        raise EvaluationError(f"threshold {selected} is outside the D4 sweep")

    documents = load_policy_documents(source_path)
    expected_texts = {
        doc.doc_id: build_indexed_string(doc.doc_id, doc.text)
        for doc in documents
    }
    golden = load_golden_questions(golden_path)
    if len(golden) != 16:
        raise EvaluationError(f"golden set must contain exactly 16 questions; got {len(golden)}")

    dense = DenseTfidfRetriever(documents)
    bm25 = BM25Index(documents)
    chroma = open_retrieval_index(persist_directory=chroma_dir, source_path=source_path)

    rows: list[EvaluationRow] = []
    for item in golden:
        expected_text = expected_texts.get(item.expected_doc_id)
        if expected_text is None:
            raise EvaluationError(f"unknown expected_doc_id {item.expected_doc_id}")
        top_hits = retrieve_hybrid_rrf(
            item.question,
            dense=dense,
            bm25=bm25,
            top_k=HIT_RATE_AT,
        )
        hybrid_top3 = tuple(hit.doc_id for hit in top_hits)
        hit_at_3 = item.expected_doc_id in hybrid_top3
        answer_result = answer(
            item.question,
            threshold=selected,
            dense=dense,
            bm25=bm25,
            chroma_index=chroma,
            prompt_path=prompt_path,
        )
        judged = judge_answer(
            item.question,
            answer_result.answer,
            expected_doc_id=item.expected_doc_id,
            expected_policy_text=expected_text,
            retrieved_source_ids=tuple(source.doc_id for source in answer_result.sources),
            retrieved_source_texts=tuple(source.text for source in answer_result.sources),
            top_doc_id=answer_result.sources[0].doc_id if answer_result.sources else None,
            refused=answer_result.refused,
            judge_fn=judge_fn,
        )
        rows.append(
            EvaluationRow(
                question_id=item.question_id,
                question=item.question,
                expected_doc_id=item.expected_doc_id,
                expected_policy_text=expected_text,
                hybrid_top3_doc_ids=hybrid_top3,
                hit_at_3=hit_at_3,
                threshold_outcome="Refused" if answer_result.refused else "Answered",
                refused=answer_result.refused,
                actual_answer=answer_result.answer,
                retrieved_source_ids=tuple(source.doc_id for source in answer_result.sources),
                retrieved_source_texts=tuple(source.text for source in answer_result.sources),
                top_doc_id=answer_result.sources[0].doc_id if answer_result.sources else None,
                top_dense_similarity=float(answer_result.top_dense_similarity or 0.0),
                threshold=selected,
                generation_backend=answer_result.generation_backend,
                retriever=answer_result.retriever,
                judge=judged,
            )
        )

    generation_backends = {row.generation_backend for row in rows}
    retrievers = {row.retriever for row in rows}
    if generation_backends != {GENERATION_BACKEND}:
        raise EvaluationError(f"unexpected D4 generation backends: {sorted(generation_backends)}")
    if retrievers != {"hybrid_rrf_k60"}:
        raise EvaluationError(f"unexpected D4 retrievers: {sorted(retrievers)}")
    if any(row.actual_answer == REFUSAL_TEXT and not row.refused for row in rows):
        raise EvaluationError("refusal text appeared without a refusal outcome")

    means = compute_means(rows)
    component_rows = componentwise_rows(rows)
    selected_ids = select_evaluation_sample(rows)
    return EvaluationResult(
        rows=tuple(rows),
        means=means,
        component_rows=component_rows,
        selected_ids=selected_ids,
        threshold=selected,
        retriever="hybrid_rrf_k60",
        generation_backend=GENERATION_BACKEND,
        judge_backend=getattr(judge_fn, "__name__", JUDGE_BACKEND) if judge_fn else JUDGE_BACKEND,
        status="pending_author_accuracy_scores",
        human_scores=None,
        mae=None,
        within_one_share=None,
        comparison_rows=(),
        worksheet_path=str(worksheet_path),
    )


def apply_human_scores(
    result: EvaluationResult,
    human_scores: Mapping[str, int],
) -> EvaluationResult:
    """Attach genuine author accuracy scores and compute agreement metrics."""
    if not isinstance(human_scores, Mapping):
        raise EvaluationError("human scores must be a mapping of question ID to 1-5")
    expected_ids = set(result.selected_ids)
    supplied_ids = set(human_scores)
    if supplied_ids != expected_ids:
        raise EvaluationError(
            "human scores must contain exactly the 8 sampled IDs; "
            f"missing={sorted(expected_ids - supplied_ids)}, extra={sorted(supplied_ids - expected_ids)}"
        )
    validated: dict[str, int] = {}
    for qid, score in human_scores.items():
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            raise EvaluationError(f"human score for {qid} must be an integer 1-5; got {score!r}")
        validated[qid] = score

    by_id = {row.question_id: row for row in result.rows}
    comparison: list[dict[str, object]] = []
    for qid in result.selected_ids:
        row = by_id[qid]
        judge_score = row.judge.scores["accuracy"]
        human_score = validated[qid]
        diff = abs(human_score - judge_score)
        comparison.append(
            {
                "Question ID": qid,
                "D4 outcome": row.threshold_outcome,
                "judge accuracy score": judge_score,
                "author accuracy score": human_score,
                "absolute difference": diff,
            }
        )
    differences = [int(item["absolute difference"]) for item in comparison]
    mae = sum(differences) / len(differences)
    within_one = sum(1 for diff in differences if diff <= 1) / len(differences)
    return replace(
        result,
        status="complete",
        human_scores=validated,
        mae=mae,
        within_one_share=within_one,
        comparison_rows=tuple(comparison),
    )


def render_markdown_report(result: EvaluationResult, *, section: bool = False) -> str:
    """Render the detailed D6 report, or the labelled support-report section."""
    title = D6_MARKER if section else "# Part D Task D6: Assistant Evaluation"
    h2 = "###" if section else "##"
    lines = [title, ""]
    if result.status == "complete":
        lines.extend(
            [
                "Status: **complete** (genuine author accuracy scores supplied).",
                "",
                f"- MAE (author vs judge accuracy): `{result.mae:.6f}`",
                f"- Within-one share: `{result.within_one_share:.6f}` ({sum(1 for item in result.comparison_rows if int(item['absolute difference']) <= 1)}/8)",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "Status: **draft — D6 is not complete**. Genuine author accuracy scores for the eight selected answers are still required.",
                "",
                f"Remaining input: eight author accuracy scores (integers 1-5) in `{result.worksheet_path}` or a JSON map keyed by Question ID. MAE and within-one share are intentionally **not computed**.",
                "",
            ]
        )

    lines.extend(
        [
            f"{h2} Backend, scope and disclosure",
            "",
            "- Rubric: `prompts/judge_rubric.txt` (accuracy, groundedness, relevance, tone, safety; integer 1-5; strict JSON with a short reason per dimension).",
            f"- Judge backend: `{result.judge_backend}` — {JUDGE_BACKEND_NOTE}",
            f"- Normalization: {NORMALIZATION_NOTE}",
            f"- Limitations: {LIMITATIONS_NOTE}",
            f"- D3 retrieval used for Hit@3: `{result.retriever}` (Hybrid RRF k=60), queried independently for all 16 questions so refusals still have a Hit@3 value.",
            f"- D4 answering: threshold `{result.threshold:.2f}` from `reports/d4_grounded_answers_summary.json`; generation backend `{result.generation_backend}` (deterministic stub, not an LLM).",
            "- Judge output is validated for exact keys, integer scores 1-5, and non-empty reasons; malformed or out-of-range output is rejected, never silently mapped.",
            "",
            f"{h2} Component-wise table (exactly 16 rows)",
            "",
            "| Question ID | expected doc ID | Retrieval Hit@3 | threshold outcome | judge accuracy score |",
            "|---|---|---|---|---|",
        ]
    )
    for row in result.component_rows:
        lines.append(
            f"| {row['Question ID']} | {row['expected doc ID']} | {row['Retrieval Hit@3']} | "
            f"{row['threshold outcome']} | {row['judge accuracy score']} |"
        )

    lines.extend(
        [
            "",
            f"{h2} Per-question evidence (all 16)",
            "",
            "| Question ID | Question | expected doc ID | D3 hybrid top-3 | D4 retrieved source IDs | D4 threshold outcome | Actual answer |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for row in result.rows:
        top3 = ", ".join(row.hybrid_top3_doc_ids) or "-"
        sources = ", ".join(row.retrieved_source_ids) or "(none: refused)"
        answer_text = row.actual_answer.replace("|", "\\|")
        lines.append(
            f"| {row.question_id} | {row.question} | {row.expected_doc_id} | {top3} | "
            f"{sources} | {row.threshold_outcome} | {answer_text} |"
        )

    lines.extend(
        [
            "",
            f"{h2} Judge scores (all 16)",
            "",
            "| Question ID | accuracy | groundedness | relevance | tone | safety |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in result.rows:
        scores = row.judge.scores
        lines.append(
            f"| {row.question_id} | {scores['accuracy']} | {scores['groundedness']} | "
            f"{scores['relevance']} | {scores['tone']} | {scores['safety']} |"
        )

    lines.extend(
        [
            "",
            f"{h2} Judge reasons (all 16)",
            "",
            "| Question ID | accuracy reason | groundedness reason | relevance reason | tone reason | safety reason |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in result.rows:
        reasons = row.judge.reasons
        cells = [reasons[dimension].replace("|", "\\|") for dimension in DIMENSIONS]
        lines.append(f"| {row.question_id} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            f"{h2} Mean judge scores across 16 answers",
            "",
            "| Dimension | Arithmetic mean |",
            "|---|---|",
        ]
    )
    for dimension in DIMENSIONS:
        lines.append(f"| {dimension} | {result.means[dimension]:.6f} |")

    lines.extend(
        [
            "",
            f"{h2} Genuine-author grading sample (exactly 8)",
            "",
            f"Selection rule: {SELECTION_RULE}",
            "",
        ]
    )
    by_id = {row.question_id: row for row in result.rows}
    if result.status == "complete" and result.comparison_rows:
        lines.extend(
            [
                "| Question ID | Question | D4 outcome | judge accuracy | author accuracy | absolute difference |",
                "|---|---|---|---|---|---|",
            ]
        )
        comparisons = {str(item["Question ID"]): item for item in result.comparison_rows}
        for qid in result.selected_ids:
            row = by_id[qid]
            item = comparisons[qid]
            lines.append(
                f"| {qid} | {row.question} | {row.threshold_outcome} | "
                f"{item['judge accuracy score']} | {item['author accuracy score']} | {item['absolute difference']} |"
            )
        lines.extend(["", f"MAE = `{result.mae:.6f}`; within-one share = `{result.within_one_share:.6f}`.", ""])
    else:
        lines.extend(
            [
                "| Question ID | Question | D4 outcome | judge accuracy | author accuracy (to be supplied) |",
                "|---|---|---|---|---|",
            ]
        )
        for qid in result.selected_ids:
            row = by_id[qid]
            lines.append(
                f"| {qid} | {row.question} | {row.threshold_outcome} | "
                f"{row.judge.scores['accuracy']} | (blank — author to fill) |"
            )
        lines.extend(["", f"Human grading worksheet: `{result.worksheet_path}`.", ""])

    lines.extend(
        [
            f"{h2} Conclusion",
            "",
            (
                "D6 is complete: five-dimension judge means, the 16-row component-wise table, "
                "and genuine author agreement metrics are all present."
                if result.status == "complete"
                else "D6 implementation and deterministic analysis are present, but D6 is not complete until the author supplies eight genuine accuracy scores. No MAE or within-one share is claimed."
            ),
            "D1-D5 behaviour and reports are unchanged; Part E is not started.",
            "",
        ]
    )
    return "\n".join(lines)


def render_worksheet(result: EvaluationResult) -> str:
    """Render the human-grading worksheet, populated when author scores exist."""
    by_id = {row.question_id: row for row in result.rows}
    human_scores = result.human_scores or {}
    complete = result.status == "complete" and bool(human_scores)
    lines = [
        "# D6 Human Grading Worksheet",
        "",
        (
            "Status: **complete** — eight genuine author accuracy scores are recorded below."
            if complete
            else "Status: **draft** — eight genuine author accuracy scores are still required."
        ),
        "",
        "Author instructions: score **accuracy only**, using the rubric bands in `prompts/judge_rubric.txt` and the question plus actual answer below. Scores are genuine author integers 1-5; judge scores are shown only for later comparison. Do not copy the judge score or use another automated judge. `(not supplied)` means the author did not provide a written reason.",
        "",
        f"Deterministic sample rule: {SELECTION_RULE}",
        "",
        "| # | Question ID | Question | D4 outcome | Actual answer | Judge accuracy (for reference only) | Author accuracy (1-5) | Author reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for index, qid in enumerate(result.selected_ids, start=1):
        row = by_id[qid]
        author_score = human_scores.get(qid, "(blank)")
        author_reason = "(not supplied)" if complete else "(blank)"
        lines.append(
            f"| {index} | {qid} | {row.question} | {row.threshold_outcome} | "
            f"{row.actual_answer.replace('|', chr(92) + '|')} | {row.judge.scores['accuracy']} | "
            f"{author_score} | {author_reason} |"
        )
    if complete:
        lines.extend(
            [
                "",
                "## Human-vs-judge comparison (all 8)",
                "",
                "| Question ID | Human accuracy | Judge accuracy | Absolute difference |",
                "|---|---|---|---|",
            ]
        )
        comparisons = {str(item["Question ID"]): item for item in result.comparison_rows}
        for qid in result.selected_ids:
            item = comparisons[qid]
            lines.append(
                f"| {qid} | {item['author accuracy score']} | {item['judge accuracy score']} | "
                f"{item['absolute difference']} |"
            )
        lines.extend(
            [
                "",
                f"MAE = `{result.mae:.6f}`; within-one share = `{result.within_one_share:.6f}`.",
                f"Author score input: `{DEFAULT_HUMAN_SCORES_PATH}`.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "",
                f"Supply the eight scores as a JSON map at `{DEFAULT_HUMAN_SCORES_PATH}`, or pass `--human-scores <path>`. Once received, `scripts/partD_d6_evaluation.py` computes MAE and within-one share and finalises the D6 report.",
                "",
            ]
        )
    return "\n".join(lines)


def render_support_section(result: EvaluationResult) -> str:
    return render_markdown_report(result, section=True)


def upsert_support_report(result: EvaluationResult, path: str | Path = DEFAULT_SUPPORT_REPORT_PATH) -> None:
    """Append the D6 marker section, or replace only an existing D6 section."""
    target = Path(path)
    original = target.read_text(encoding="utf-8") if target.exists() else ""
    section = render_support_section(result).rstrip() + "\n"
    index = original.find(D6_MARKER)
    if index == -1:
        separator = "" if original.endswith("\n") else "\n"
        updated = original + separator + "\n" + section
    else:
        updated = original[:index] + section
    target.write_text(updated, encoding="utf-8")


def build_summary(result: EvaluationResult) -> dict[str, object]:
    """JSON-serialisable D6 summary artifact."""
    return {
        "status": result.status,
        "d6_complete": result.status == "complete",
        "rubric_path": str(DEFAULT_RUBRIC_PATH),
        "judge_backend": result.judge_backend,
        "judge_backend_note": JUDGE_BACKEND_NOTE,
        "normalization": NORMALIZATION_NOTE,
        "limitations": LIMITATIONS_NOTE,
        "d4_threshold": result.threshold,
        "d4_retriever": result.retriever,
        "d4_generation_backend": result.generation_backend,
        "sample_selection_rule": SELECTION_RULE,
        "selected_question_ids": list(result.selected_ids),
        "mean_judge_scores": result.means,
        "componentwise_rows": list(result.component_rows),
        "rows": [
            {
                "question_id": row.question_id,
                "question": row.question,
                "expected_doc_id": row.expected_doc_id,
                "hybrid_top3_doc_ids": list(row.hybrid_top3_doc_ids),
                "retrieval_hit_at_3": row.hit_at_3,
                "threshold_outcome": row.threshold_outcome,
                "actual_answer": row.actual_answer,
                "retrieved_source_ids": list(row.retrieved_source_ids),
                "top_doc_id": row.top_doc_id,
                "top_dense_similarity": row.top_dense_similarity,
                "judge_backend": row.judge.backend,
                "judge_scores": row.judge.scores,
                "judge_reasons": row.judge.reasons,
            }
            for row in result.rows
        ],
        "human_grading": {
            "required_input": "Eight genuine author accuracy scores (integers 1-5) for selected_question_ids.",
            "worksheet_path": result.worksheet_path,
            "scores_path": str(DEFAULT_HUMAN_SCORES_PATH),
            "scores": result.human_scores or {},
            "mae": result.mae,
            "within_one_share": result.within_one_share,
            "comparison_rows": list(result.comparison_rows),
        },
    }
