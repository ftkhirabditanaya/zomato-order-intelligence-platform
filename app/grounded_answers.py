"""Part D Task 4: grounded answers + similarity-threshold guardrail.

Uses D3's best-performing retriever (Hybrid RRF, k=60, highest measured MRR)
for retrieval and the persisted D2 Chroma cosine collection for the
similarity-threshold guardrail.

Generation backend: deterministic stub (no local generative LLM available).
The stub returns the top retrieved policy text verbatim, as permitted by the
project dependency table. This is not an LLM.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

from app.retrieval_evaluation import (
    BM25Index,
    DenseTfidfRetriever,
    RRF_K,
    TOP_K,
    load_golden_questions,
    reciprocal_rank_fusion,
)
from app.retrieval_index import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_SOURCE_PATH,
    distance_to_similarity,
    load_policy_documents,
    open_retrieval_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = PROJECT_ROOT / "prompts" / "rag_answer.txt"
OOS_PATH = PROJECT_ROOT / "data" / "oos_questions.json"

REFUSAL_TEXT = "I don't have information about that. Please contact support."
THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)

BEST_RETRIEVER = "hybrid_rrf_k60"
BEST_RETRIEVER_REASON = (
    "Hybrid RRF (k=60) had the highest measured MRR in D3 (0.653646) "
    "and tied for best Hit@3 (0.8125); it combines dense TF-IDF cosine and "
    "BM25 rankings. Cross-encoder (d) was identical to (c) due to unavailable "
    "local cross-encoder."
)
GENERATION_BACKEND = "deterministic_stub_top_policy_verbatim"
GENERATION_BACKEND_NOTE = (
    "No local generative LLM/model is available in this environment and no "
    "external API/key is used. Per project dependency-table stub behaviour, "
    "the answer is the top retrieved policy text returned verbatim. This is a "
    "deterministic stub, not an LLM."
)
PROMPT_INSTRUCTION = "Answer only using the context below. If the answer is not in the context, say you do not know"


class GroundedAnswerError(ValueError):
    """Invalid D4 input or configuration."""


@dataclass(frozen=True)
class OOSQuestion:
    id: str
    question: str
    kind: str


@dataclass(frozen=True)
class RetrievedSource:
    doc_id: str
    text: str
    rank: int
    score: float


@dataclass(frozen=True)
class AnswerResult:
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    top_dense_similarity: float | None
    threshold: float | None
    sources: tuple[RetrievedSource, ...]
    prompt: str | None
    generation_backend: str
    retriever: str


@dataclass(frozen=True)
class ThresholdRow:
    threshold: float
    golden_answered: int
    golden_total: int
    golden_answered_share: float
    oos_refused: int
    oos_total: int
    oos_refusal_share: float
    combined_correct: int
    combined_total: int
    combined_correct_rate: float


def load_prompt_template(path: str | Path = PROMPT_PATH) -> str:
    text = Path(path).read_text(encoding="utf-8")
    if PROMPT_INSTRUCTION not in text:
        raise GroundedAnswerError("rag_answer.txt missing required instruction")
    if "policy assistant" not in text.lower():
        raise GroundedAnswerError("rag_answer.txt missing policy assistant role")
    if "{context}" not in text or "{question}" not in text:
        raise GroundedAnswerError("rag_answer.txt missing {context} or {question} placeholder")
    return text


def load_oos_questions(path: str | Path = OOS_PATH) -> list[OOSQuestion]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 8:
        raise GroundedAnswerError(f"oos_questions.json must contain exactly 8 questions; got {len(raw) if isinstance(raw, list) else type(raw).__name__}")
    questions: list[OOSQuestion] = []
    seen: set[str] = set()
    for i, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise GroundedAnswerError(f"OOS item #{i} must be an object")
        qid = item.get("id")
        question = item.get("question")
        kind = item.get("kind")
        if not isinstance(qid, str) or not qid.strip():
            raise GroundedAnswerError(f"OOS item #{i} missing id")
        if qid in seen:
            raise GroundedAnswerError(f"duplicate OOS id {qid}")
        seen.add(qid)
        if not isinstance(question, str) or not question.strip():
            raise GroundedAnswerError(f"OOS item {qid} missing question")
        if kind not in {"near_domain", "far_domain"}:
            raise GroundedAnswerError(f"OOS item {qid} has invalid kind {kind!r}")
        questions.append(OOSQuestion(id=qid, question=question, kind=kind))
    near = sum(1 for q in questions if q.kind == "near_domain")
    far = sum(1 for q in questions if q.kind == "far_domain")
    if near < 3 or far < 3:
        raise GroundedAnswerError(f"need >=3 near-domain and >=3 far-domain; got near={near} far={far}")
    return questions


def format_context(sources: Sequence[RetrievedSource]) -> str:
    if not sources:
        return "(no retrieved policy context)"
    return "\n\n".join(f"[{s.doc_id}] {s.text}" for s in sources)


def build_rag_prompt(question: str, sources: Sequence[RetrievedSource], *, template_path: str | Path = PROMPT_PATH) -> str:
    template = load_prompt_template(template_path)
    context = format_context(sources)
    return template.format(context=context, question=question)


def deterministic_stub_generate(prompt: str, sources: Sequence[RetrievedSource]) -> str:
    """Permitted stub: return top retrieved policy text verbatim. Not an LLM."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise GroundedAnswerError("prompt must be non-empty")
    if not sources:
        return "I do not know."
    return sources[0].text


def top_dense_similarity_from_collection(index, question: str) -> float:
    """Top dense cosine similarity from persisted D2 Chroma collection (1 - distance).

    The D2 TF-IDF embedder rejects zero-norm (OOV) queries. In that case there is
    no in-vocabulary dense evidence; we return 0.0 similarity so the guardrail
    refuses rather than crashing. This matches D3 zero-similarity OOV handling.
    """
    if not isinstance(question, str) or not question.strip():
        raise GroundedAnswerError("question must be non-empty")
    try:
        query_embedding = index.embedder.embed_query(question)
    except Exception as exc:
        # D2 TF-IDF OOV query: zero norm -> no dense similarity evidence.
        name = type(exc).__name__
        if "InvalidEmbeddingError" in name or "zero L2 norm" in str(exc):
            return 0.0
        raise
    result = index.collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=1,
        include=["distances"],
    )
    distances = (result.get("distances") or [[]])[0]
    if not distances:
        raise GroundedAnswerError("Chroma returned no distances for similarity guardrail")
    distance = float(distances[0])
    return float(distance_to_similarity(distance))


def retrieve_hybrid_rrf(question: str, *, dense: DenseTfidfRetriever, bm25: BM25Index, top_k: int = TOP_K) -> list[RetrievedSource]:
    dense_hits = dense.search(question, top_k=top_k)
    bm25_hits = bm25.search(question, top_k=top_k)
    fused = reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K, top_k=top_k)
    return [RetrievedSource(doc_id=hit.doc_id, text=hit.text, rank=hit.rank, score=hit.score) for hit in fused]


def answer(question: str, *, threshold: float, dense: DenseTfidfRetriever, bm25: BM25Index, chroma_index, prompt_path: str | Path = PROMPT_PATH, top_k: int = TOP_K) -> AnswerResult:
    if not isinstance(question, str) or not question.strip():
        raise GroundedAnswerError("question must be a non-empty string")
    if not isinstance(threshold, (int, float)):
        raise GroundedAnswerError("threshold must be numeric")
    threshold = float(threshold)

    top_sim = top_dense_similarity_from_collection(chroma_index, question)
    if top_sim < threshold:
        return AnswerResult(
            question=question,
            answer=REFUSAL_TEXT,
            refused=True,
            refusal_reason="top_dense_similarity_below_threshold",
            top_dense_similarity=top_sim,
            threshold=threshold,
            sources=tuple(),
            prompt=None,
            generation_backend=GENERATION_BACKEND,
            retriever=BEST_RETRIEVER,
        )

    sources = retrieve_hybrid_rrf(question, dense=dense, bm25=bm25, top_k=top_k)
    prompt = build_rag_prompt(question, sources, template_path=prompt_path)
    generated = deterministic_stub_generate(prompt, sources)
    return AnswerResult(
        question=question,
        answer=generated,
        refused=False,
        refusal_reason=None,
        top_dense_similarity=top_sim,
        threshold=threshold,
        sources=tuple(sources),
        prompt=prompt,
        generation_backend=GENERATION_BACKEND,
        retriever=BEST_RETRIEVER,
    )


def evaluate_thresholds(
    *,
    thresholds: Sequence[float] = THRESHOLDS,
    source_path: str | Path = DEFAULT_SOURCE_PATH,
    golden_path: str | Path = PROJECT_ROOT / "data" / "golden_set.json",
    oos_path: str | Path = OOS_PATH,
    prompt_path: str | Path = PROMPT_PATH,
    chroma_dir: str | Path = DEFAULT_CHROMA_DIR,
    top_k: int = TOP_K,
) -> dict[str, object]:
    thresholds = tuple(float(t) for t in thresholds)
    if list(thresholds) != [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        raise GroundedAnswerError("threshold sweep must evaluate exactly 0.25,0.30,0.35,0.40,0.45,0.50")

    documents = load_policy_documents(source_path)
    golden = load_golden_questions(golden_path)
    oos = load_oos_questions(oos_path)
    prompt_template = load_prompt_template(prompt_path)

    dense = DenseTfidfRetriever(documents)
    bm25 = BM25Index(documents)

    chroma = open_retrieval_index(persist_directory=chroma_dir, source_path=source_path)
    try:
        golden_sims = [(q, top_dense_similarity_from_collection(chroma, q.question)) for q in golden]
        oos_sims = [(q, top_dense_similarity_from_collection(chroma, q.question)) for q in oos]

        rows: list[ThresholdRow] = []
        for threshold in thresholds:
            golden_answered = sum(1 for _, sim in golden_sims if sim >= threshold)
            golden_total = len(golden_sims)
            oos_refused = sum(1 for _, sim in oos_sims if sim < threshold)
            oos_total = len(oos_sims)
            combined_correct = golden_answered + oos_refused
            combined_total = golden_total + oos_total
            rows.append(
                ThresholdRow(
                    threshold=threshold,
                    golden_answered=golden_answered,
                    golden_total=golden_total,
                    golden_answered_share=golden_answered / golden_total,
                    oos_refused=oos_refused,
                    oos_total=oos_total,
                    oos_refusal_share=oos_refused / oos_total,
                    combined_correct=combined_correct,
                    combined_total=combined_total,
                    combined_correct_rate=combined_correct / combined_total,
                )
            )

        best = sorted(rows, key=lambda r: (-r.combined_correct_rate, r.threshold))[0]

        # representative examples at selected threshold
        example_golden = answer(golden[0].question, threshold=best.threshold, dense=dense, bm25=bm25, chroma_index=chroma, prompt_path=prompt_path, top_k=top_k)
        # choose one refused OOS example at selected threshold when available
        refused_oos = None
        answered_oos = None
        for q, _ in oos_sims:
            res = answer(q.question, threshold=best.threshold, dense=dense, bm25=bm25, chroma_index=chroma, prompt_path=prompt_path, top_k=top_k)
            if res.refused and refused_oos is None:
                refused_oos = res
            if (not res.refused) and answered_oos is None:
                answered_oos = res
            if refused_oos is not None and answered_oos is not None:
                break
        example_oos_refused = refused_oos or (answered_oos)
        example_oos_answered = answered_oos

        return {
            "thresholds": thresholds,
            "rows": rows,
            "selected_threshold": best.threshold,
            "selected_row": best,
            "golden_questions": golden,
            "oos_questions": oos,
            "golden_similarities": [(q.question_id, q.expected_doc_id, q.question, sim) for q, sim in golden_sims],
            "oos_similarities": [(q.id, q.kind, q.question, sim) for q, sim in oos_sims],
            "example_golden_answer": example_golden,
            "example_oos_refused": example_oos_refused,
            "example_oos_answered": example_oos_answered,
            "best_retriever": BEST_RETRIEVER,
            "best_retriever_reason": BEST_RETRIEVER_REASON,
            "generation_backend": GENERATION_BACKEND,
            "generation_backend_note": GENERATION_BACKEND_NOTE,
            "prompt_path": str(prompt_path),
            "prompt_instruction": PROMPT_INSTRUCTION,
            "refusal_text": REFUSAL_TEXT,
            "prompt_template": prompt_template,
        }
    finally:
        chroma.close()


def render_markdown_report(result: dict[str, object]) -> str:
    rows = result["rows"]
    assert isinstance(rows, list)
    lines: list[str] = []
    lines.append("# Part D D4: Grounded Answers and Similarity-Threshold Guardrail")
    lines.append("")
    lines.append("## Objective")
    lines.append("")
    lines.append("Build a grounded policy answer flow that retrieves context with the best-performing D3 retriever (Hybrid RRF k=60), answers using retrieved policy context only, and refuses out-of-scope/low-similarity questions using a dense cosine similarity threshold from the persisted D2 Chroma collection.")
    lines.append("")
    lines.append("## Prompt design")
    lines.append("")
    lines.append("- Role: policy assistant for Zomato Order Intelligence Platform.")
    lines.append(f"- Required instruction (exact): `{result['prompt_instruction']}`")
    lines.append("- Template placeholders: `{context}` and `{question}`; context is formatted as `[doc_id] <indexed policy text>`.")
    lines.append("")
    lines.append("## Best-performing D3 retriever")
    lines.append("")
    lines.append(f"- Retriever: `{result['best_retriever']}`")
    lines.append(f"- Justification: {result['best_retriever_reason']}")
    lines.append("")
    lines.append("## Answer generation backend")
    lines.append("")
    lines.append(f"- Backend: `{result['generation_backend']}`")
    lines.append(f"- Disclosure: {result['generation_backend_note']}")
    lines.append("")
    lines.append("## Out-of-scope questions (8)")
    lines.append("")
    lines.append("| ID | Kind | Question |")
    lines.append("|---|---|---|")
    for q in result["oos_questions"]:
        qtext = q.question.replace('|', '\\|')
        lines.append(f"| {q.id} | {q.kind} | {qtext} |")
    lines.append("")
    lines.append("## Similarity-threshold guardrail")
    lines.append("")
    lines.append("- Similarity source: top dense cosine similarity from the persisted D2 Chroma collection (`chroma_store`, cosine space).")
    lines.append("- Calculation: Chroma returns cosine distance; similarity is computed as `1 - distance` (D2 `distance_to_similarity`).")
    lines.append("- RRF/BM25 scores are not used as the guardrail similarity.")
    lines.append(f"- Refusal rule: if top dense cosine similarity < threshold, return exactly `{result['refusal_text']}` and do not generate an answer.")
    lines.append("- If similarity >= threshold, retrieve context with Hybrid RRF and generate a grounded answer (deterministic stub = top retrieved policy text verbatim).")
    lines.append("")
    lines.append("## Threshold sweep (6 rows)")
    lines.append("")
    lines.append("| Threshold | Golden answered / 16 | Golden answered share | OOS refused / 8 | OOS refusal share | Combined correct / 24 | Combined correct-behaviour rate |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row.threshold:.2f} | {row.golden_answered}/{row.golden_total} | {row.golden_answered_share:.4f} | {row.oos_refused}/{row.oos_total} | {row.oos_refusal_share:.4f} | {row.combined_correct}/{row.combined_total} | {row.combined_correct_rate:.4f} |"
        )
    lines.append("")
    best = result["selected_row"]
    lines.append("## Selected threshold")
    lines.append("")
    lines.append(f"- Selected threshold: **{best.threshold:.2f}** (highest combined correct-behaviour rate; tie-break would choose the lower threshold).")
    lines.append(f"- Combined rate: **{best.combined_correct_rate:.4f}** ({best.combined_correct}/{best.combined_total}); golden answered share {best.golden_answered_share:.4f}; OOS refusal share {best.oos_refusal_share:.4f}.")
    lines.append("- Why too high is harmful: a high threshold refuses valid in-scope golden questions (lower golden answered share), preventing users from receiving policy-grounded answers.")
    lines.append("- Why too low is harmful: a low threshold allows unsupported/out-of-scope questions through (lower OOS refusal share), risking ungrounded or misleading answers.")
    lines.append("")
    lines.append("## Examples")
    lines.append("")
    ex = result["example_golden_answer"]
    lines.append("### Grounded answer example (golden)")
    lines.append("")
    lines.append(f"- Question: {ex.question}")
    lines.append(f"- Top dense similarity: {ex.top_dense_similarity:.6f} (threshold {ex.threshold:.2f})")
    lines.append(f"- Refused: {ex.refused}")
    lines.append(f"- Retrieved source IDs: {[s.doc_id for s in ex.sources]}")
    lines.append(f"- Answer: {ex.answer}")
    lines.append("")
    exr = result["example_oos_refused"]
    if exr is not None:
        lines.append("### Refusal example (out-of-scope)")
        lines.append("")
        lines.append(f"- Question: {exr.question}")
        lines.append(f"- Top dense similarity: {exr.top_dense_similarity:.6f} (threshold {exr.threshold:.2f})")
        lines.append(f"- Refused: {exr.refused}")
        lines.append(f"- Answer: {exr.answer}")
        lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Generation is a deterministic stub (top retrieved policy text verbatim), not an LLM; it does not compose multi-policy answers or paraphrase.")
    lines.append("- Retrieval uses lexical D3 methods (TF-IDF cosine + BM25) over 18 short policies; semantic paraphrases can still score low/high unpredictably.")
    lines.append("- Threshold is tuned on only 16 golden + 8 OOS questions (small sample); it is not a production-calibrated safety boundary.")
    lines.append("- Guardrail uses dense cosine similarity only, as specified; it does not verify answer factuality beyond retrieval grounding.")
    lines.append("- D5/D6 (input/output guardrails beyond threshold, full evaluation) are not implemented.")
    return "\n".join(lines) + "\n"
