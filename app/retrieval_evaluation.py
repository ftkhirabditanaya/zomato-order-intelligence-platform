"""Part D Task 3: retrieval strategies and measurement over the 18 help-centre policies.

This module compares four retrievers on the 16-question golden set:
  (a) dense TF-IDF cosine (D2 fallback, not a sentence-embedding model)
  (b) BM25 keyword retrieval
  (c) hybrid Reciprocal Rank Fusion (RRF), k=60
  (d) hybrid + cross-encoder reranking

D2 used TF-IDF because no sentence-embedding model is cached locally. The same
TF-IDF stand-in is reused here for (a). No cross-encoder model is cached or
runnable in this environment (sentence_transformers/transformers import path is
broken by the TensorFlow+NumPy 2.4.4 mismatch and no local model cache exists),
so retriever (d) is explicitly identical to (c) and this is not hidden.

No source corpus, golden set, or D2 index is mutated by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from app.retrieval_index import (
    PolicyDocument,
    TfidfEmbedder,
    build_policy_chunks,
    load_policy_documents,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"

TOP_K = 10
RRF_K = 60
HIT_RATE_AT = 3

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

DENSE_BACKEND = "tfidf_cosine_fallback"
DENSE_BACKEND_NOTE = (
    "D2 TF-IDF cosine stand-in reused (scikit-learn TfidfVectorizer, word 1-2 grams, "
    "L2-normalised). Not a semantic sentence-embedding model: no sentence-embedding "
    "model is cached locally and none was downloaded."
)
CROSS_ENCODER_MODEL = None
CROSS_ENCODER_NOTE = (
    "No local cross-encoder was available or runnable in this environment "
    "(no cached model; sentence_transformers import path is broken by the "
    "TensorFlow+NumPy 2.4.4 mismatch). Retriever (d) is identical to (c); "
    "no reranking was performed."
)


class RetrievalEvaluationError(ValueError):
    """Invalid retrieval input or evaluation invariant failure."""


@dataclass(frozen=True)
class RetrievalHit:
    doc_id: str
    score: float
    rank: int
    text: str = ""


@dataclass(frozen=True)
class GoldenQuestion:
    question_id: str
    question: str
    expected_doc_id: str


@dataclass(frozen=True)
class QuestionEvaluation:
    question_id: str
    question: str
    expected_doc_id: str
    dense_rank: int | None
    bm25_rank: int | None
    hybrid_rank: int | None
    hybrid_ce_rank: int | None
    dense_top10: tuple[str, ...]
    bm25_top10: tuple[str, ...]
    hybrid_top10: tuple[str, ...]
    hybrid_ce_top10: tuple[str, ...]

    def rank_label(self, field: str) -> str:
        value = getattr(self, field)
        return "miss" if value is None else str(value)


@dataclass(frozen=True)
class RetrieverMetrics:
    retriever: str
    hit_rate_at_3: float
    mrr: float
    hits_at_3: int
    total_questions: int


def tokenize_for_bm25(text: str) -> list[str]:
    """Required BM25 tokeniser: lowercase letter/digit tokens only."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return TOKEN_PATTERN.findall(text.lower())


def load_golden_questions(path: str | Path = DEFAULT_GOLDEN_PATH) -> list[GoldenQuestion]:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrievalEvaluationError(f"cannot read golden set {source}: {exc}") from exc
    if not isinstance(raw, list) or len(raw) != 16:
        raise RetrievalEvaluationError(
            f"golden set must contain exactly 16 questions; got {len(raw) if isinstance(raw, list) else type(raw).__name__}"
        )
    questions: list[GoldenQuestion] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise RetrievalEvaluationError(f"golden question #{index} is not an object")
        question = item.get("question")
        expected = item.get("expected_doc_id")
        if not isinstance(question, str) or not question.strip():
            raise RetrievalEvaluationError(f"golden question #{index} has empty question")
        if not isinstance(expected, str) or not expected.strip():
            raise RetrievalEvaluationError(f"golden question #{index} has empty expected_doc_id")
        qid = f"Q{index:02d}"
        questions.append(GoldenQuestion(question_id=qid, question=question, expected_doc_id=expected))
    return questions


class BM25Index:
    """Small BM25Okapi-style index over tokenised policy strings.

    Uses term frequency, inverse document frequency and document-length
    normalisation. Returns only positive-scoring documents.
    """

    def __init__(self, documents: Sequence[PolicyDocument], *, k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise RetrievalEvaluationError("BM25 index requires at least one document")
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be between 0 and 1")
        self.documents = tuple(documents)
        self.doc_ids = tuple(doc.doc_id for doc in documents)
        self.texts = tuple(doc.indexed_text for doc in documents)
        self.k1 = float(k1)
        self.b = float(b)
        self.corpus_tokens = tuple(tokenize_for_bm25(text) for text in self.texts)
        self.doc_lengths = tuple(len(tokens) for tokens in self.corpus_tokens)
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths)
        self.n_docs = len(self.corpus_tokens)
        self.doc_freqs: dict[str, int] = {}
        self.term_freqs: list[dict[str, int]] = []
        for tokens in self.corpus_tokens:
            tf: dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            self.term_freqs.append(tf)
            for token in set(tokens):
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
        if any(len(tokens) == 0 for tokens in self.corpus_tokens):
            raise RetrievalEvaluationError("BM25 corpus contains an empty tokenised document")

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        # Standard BM25 IDF with +1 inside log to keep non-negative for small corpora.
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, query: str) -> list[float]:
        query_tokens = tokenize_for_bm25(query)
        scores: list[float] = []
        for index, tf in enumerate(self.term_freqs):
            dl = self.doc_lengths[index]
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += self.idf(term) * ((freq * (self.k1 + 1.0)) / denom)
            scores.append(float(score))
        return scores

    def search(self, query: str, *, top_k: int = TOP_K) -> list[RetrievalHit]:
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        scores = self.score(query)
        ranked: list[tuple[str, float, str]] = []
        for doc_id, score, text in zip(self.doc_ids, scores, self.texts):
            if score > 0.0:
                ranked.append((doc_id, float(score), text))
        # Deterministic: score desc, doc_id asc.
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return [
            RetrievalHit(doc_id=doc_id, score=score, rank=rank, text=text)
            for rank, (doc_id, score, text) in enumerate(ranked[:top_k], start=1)
        ]


class DenseTfidfRetriever:
    """Dense cosine retriever backed by the D2 TF-IDF fallback embedder."""

    backend = DENSE_BACKEND
    description = DENSE_BACKEND_NOTE

    def __init__(self, documents: Sequence[PolicyDocument]):
        if not documents:
            raise RetrievalEvaluationError("dense retriever requires at least one document")
        self.documents = tuple(documents)
        chunks = build_policy_chunks(list(self.documents))
        self.chunks = tuple(chunks)
        self.embedder = TfidfEmbedder.fit([chunk.text for chunk in self.chunks])
        self.matrix = self.embedder.transform([chunk.text for chunk in self.chunks])
        self.chunk_doc_ids = tuple(chunk.doc_id for chunk in self.chunks)
        self.chunk_texts = tuple(chunk.text for chunk in self.chunks)

    def _embed_query_safe(self, query: str) -> np.ndarray:
        """Embed query; return zero vector when no vocabulary token matches.

        D2's embedder correctly rejects zero-norm vectors for index construction.
        For retrieval evaluation, an out-of-vocabulary query should produce no
        similarity signal (all zeros) rather than crashing the comparison.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        raw = self.embedder.vectorizer.transform([query]).toarray().astype(np.float64)[0]
        norm = float(np.linalg.norm(raw))
        if norm == 0.0:
            return raw
        return raw / norm

    def search(self, query: str, *, top_k: int = TOP_K) -> list[RetrievalHit]:
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query_vector = self._embed_query_safe(query)
        sims = np.asarray(self.matrix @ query_vector, dtype=np.float64)
        ranked = sorted(
            range(len(self.chunk_doc_ids)),
            key=lambda index: (-float(sims[index]), self.chunk_doc_ids[index]),
        )
        return [
            RetrievalHit(
                doc_id=self.chunk_doc_ids[index],
                score=float(sims[index]),
                rank=rank,
                text=self.chunk_texts[index],
            )
            for rank, index in enumerate(ranked[:top_k], start=1)
        ]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalHit]],
    *,
    k: int = RRF_K,
    top_k: int = TOP_K,
) -> list[RetrievalHit]:
    """Fuse rankings with RRF: score += 1/(k + rank). k must be 60 for D3."""
    if k != RRF_K:
        raise ValueError(f"D3 requires RRF k={RRF_K}; got {k}")
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    scores: dict[str, float] = {}
    texts: dict[str, str] = {}
    for ranking in rankings:
        for hit in ranking:
            if hit.rank <= 0:
                raise ValueError("ranks must be positive")
            scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + (1.0 / (k + hit.rank))
            texts.setdefault(hit.doc_id, hit.text)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        RetrievalHit(doc_id=doc_id, score=score, rank=rank, text=texts.get(doc_id, ""))
        for rank, (doc_id, score) in enumerate(ranked[:top_k], start=1)
    ]


def rank_of(hits: Sequence[RetrievalHit], expected_doc_id: str) -> int | None:
    for hit in hits:
        if hit.doc_id == expected_doc_id:
            return hit.rank
    return None


def hit_rate_at_k(ranks: Sequence[int | None], *, k: int = HIT_RATE_AT) -> float:
    if not ranks:
        raise ValueError("ranks must not be empty")
    if k <= 0:
        raise ValueError("k must be positive")
    hits = sum(1 for rank in ranks if rank is not None and rank <= k)
    return hits / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    if not ranks:
        raise ValueError("ranks must not be empty")
    total = 0.0
    for rank in ranks:
        if rank is None:
            continue
        if rank <= 0:
            raise ValueError("rank must be positive")
        total += 1.0 / rank
    return total / len(ranks)


def build_metrics(name: str, ranks: Sequence[int | None]) -> RetrieverMetrics:
    hits = sum(1 for rank in ranks if rank is not None and rank <= HIT_RATE_AT)
    return RetrieverMetrics(
        retriever=name,
        hit_rate_at_3=hit_rate_at_k(ranks, k=HIT_RATE_AT),
        mrr=mean_reciprocal_rank(ranks),
        hits_at_3=hits,
        total_questions=len(ranks),
    )


def evaluate_retrievers(
    *,
    source_path: str | Path = PROJECT_ROOT / "data" / "help_center.json",
    golden_path: str | Path = DEFAULT_GOLDEN_PATH,
    top_k: int = TOP_K,
) -> dict[str, object]:
    """Evaluate all 4 retrievers on all 16 golden questions."""
    documents = load_policy_documents(source_path)
    questions = load_golden_questions(golden_path)
    expected_ids = {doc.doc_id for doc in documents}
    for question in questions:
        if question.expected_doc_id not in expected_ids:
            raise RetrievalEvaluationError(
                f"golden question {question.question_id} expects unknown doc_id {question.expected_doc_id!r}"
            )

    dense = DenseTfidfRetriever(documents)
    bm25 = BM25Index(documents)

    rows: list[QuestionEvaluation] = []
    for question in questions:
        dense_hits = dense.search(question.question, top_k=top_k)
        bm25_hits = bm25.search(question.question, top_k=top_k)
        hybrid_hits = reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K, top_k=top_k)
        # (d) Cross-encoder unavailable: identical to (c), candidate set preserved.
        hybrid_ce_hits = list(hybrid_hits)
        rows.append(
            QuestionEvaluation(
                question_id=question.question_id,
                question=question.question,
                expected_doc_id=question.expected_doc_id,
                dense_rank=rank_of(dense_hits, question.expected_doc_id),
                bm25_rank=rank_of(bm25_hits, question.expected_doc_id),
                hybrid_rank=rank_of(hybrid_hits, question.expected_doc_id),
                hybrid_ce_rank=rank_of(hybrid_ce_hits, question.expected_doc_id),
                dense_top10=tuple(hit.doc_id for hit in dense_hits),
                bm25_top10=tuple(hit.doc_id for hit in bm25_hits),
                hybrid_top10=tuple(hit.doc_id for hit in hybrid_hits),
                hybrid_ce_top10=tuple(hit.doc_id for hit in hybrid_ce_hits),
            )
        )

    metrics = [
        build_metrics("dense_tfidf_cosine", [row.dense_rank for row in rows]),
        build_metrics("bm25", [row.bm25_rank for row in rows]),
        build_metrics("hybrid_rrf_k60", [row.hybrid_rank for row in rows]),
        build_metrics("hybrid_rrf_then_cross_encoder", [row.hybrid_ce_rank for row in rows]),
    ]
    return {
        "documents": documents,
        "questions": questions,
        "rows": rows,
        "metrics": metrics,
        "dense_backend": DENSE_BACKEND,
        "dense_backend_note": DENSE_BACKEND_NOTE,
        "dense_embedder_description": dense.embedder.description,
        "cross_encoder_model": CROSS_ENCODER_MODEL,
        "cross_encoder_note": CROSS_ENCODER_NOTE,
        "rrf_k": RRF_K,
        "top_k": top_k,
        "bm25_tokenizer": "re.findall(r\"[a-z0-9]+\", text.lower())",
    }


def render_markdown_report(result: dict[str, object]) -> str:
    rows = result["rows"]
    metrics = result["metrics"]
    assert isinstance(rows, list)
    assert isinstance(metrics, list)
    lines: list[str] = []
    lines.append("# Part D D3: Retrieval Strategies and Measurement")
    lines.append("")
    lines.append("## Objective")
    lines.append("")
    lines.append(
        "Compare four retrieval strategies on the 18-policy help-centre corpus using the 16-question golden set. "
        "The goal is to measure which strategy ranks the expected policy highest and to explain concrete failures "
        "from the actual measured rankings."
    )
    lines.append("")
    lines.append("## Retrieval strategies")
    lines.append("")
    lines.append("1. **Dense retrieval (TF-IDF cosine stand-in).** Reuses the D2 TF-IDF vectorizer/embedder over the exact indexed strings `\"<doc_id>: <text>\"`. Query/document cosine similarity is used for ranking (top 10). This is **not** a semantic sentence-embedding model. Out-of-vocabulary queries produce a zero similarity vector (no lexical signal) rather than an error.")
    lines.append("2. **BM25 keyword retrieval.** Custom BM25Okapi-style scoring over the same indexed strings. Tokenisation is `re.findall(r\"[a-z0-9]+\", text.lower())` (so `ZPOL-GC-04` -> `[\"zpol\", \"gc\", \"04\"]`). Uses term frequency, inverse document frequency, and document-length normalisation (`k1=1.5`, `b=0.75`). Only documents with positive BM25 scores are returned; ranking is score desc, then doc_id asc; top 10.")
    lines.append("3. **Hybrid Reciprocal Rank Fusion (RRF).** Fuses dense top-10 and BM25 top-10 with `score = 1/(k + dense_rank) + 1/(k + bm25_rank)`, `k=60`. Documents present in only one ranking contribute only that ranking's term; missing-side rank is not fabricated. Deterministic tie-break: fused score desc, then doc_id asc; top 10.")
    lines.append(f"4. **Hybrid + cross-encoder reranking.** Intended to rerank the hybrid top-10 candidates with a local cross-encoder while preserving the candidate set. **Fallback used:** {result['cross_encoder_note']}")
    lines.append("")
    lines.append("## Actual backends / fallbacks")
    lines.append("")
    lines.append(f"- Dense backend: `{result['dense_backend']}`. {result['dense_backend_note']}")
    lines.append(f"- BM25: in-repo BM25Okapi-style implementation (no `rank_bm25` package installed); tokeniser `{result['bm25_tokenizer']}`.")
    lines.append(f"- RRF: `k={result['rrf_k']}` (exact).")
    lines.append(f"- Cross-encoder: `{result['cross_encoder_model']}`. {result['cross_encoder_note']}")
    lines.append("")
    lines.append("## 16-question rank table")
    lines.append("")
    lines.append("Ranks are 1-based positions of the expected document within the top 10; `miss` means the expected document was not returned in the top 10.")
    lines.append("")
    lines.append("| Q | Question | Expected | Dense (TF-IDF cosine) | BM25 | Hybrid RRF (k=60) | Hybrid + cross-encoder |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for row in rows:
        q = row.question.replace("|", "\\|")
        lines.append(
            f"| {row.question_id} | {q} | `{row.expected_doc_id}` | {row.rank_label('dense_rank')} | {row.rank_label('bm25_rank')} | {row.rank_label('hybrid_rank')} | {row.rank_label('hybrid_ce_rank')} |"
        )
    lines.append("")
    lines.append("## Metrics")
    lines.append("")
    lines.append("Hit Rate@3 is the fraction of the 16 questions whose expected document appears at rank 1-3. MRR is the mean of `1/rank` over all 16 questions (miss contributes 0).")
    lines.append("")
    lines.append("| Retriever | Hit Rate@3 | Hits@3 / 16 | MRR |")
    lines.append("|---|---:|---:|---:|")
    for metric in metrics:
        lines.append(
            f"| {metric.retriever} | {metric.hit_rate_at_3:.6f} ({metric.hit_rate_at_3*100:.2f}%) | {metric.hits_at_3}/{metric.total_questions} | {metric.mrr:.6f} |"
        )
    lines.append("")
    lines.append("## Metric verification (from the table)")
    lines.append("")
    # include explicit arithmetic
    for metric, field in [
        ("dense_tfidf_cosine", "dense_rank"),
        ("bm25", "bm25_rank"),
        ("hybrid_rrf_k60", "hybrid_rank"),
        ("hybrid_rrf_then_cross_encoder", "hybrid_ce_rank"),
    ]:
        vals = [getattr(r, field) for r in rows]
        hits = [r for r in vals if r is not None and r <= 3]
        rr_terms = [f"1/{r}" if r is not None else "0" for r in vals]
        mrr = sum((1.0 / r) if r is not None else 0.0 for r in vals) / len(vals)
        lines.append(f"- **{metric}**: Hit@3 ranks in top3 = {len(hits)}/16 = {len(hits)/16:.6f}. MRR = ({' + '.join(rr_terms)})/16 = {mrr:.6f}.")
    lines.append("")
    lines.append("## Failure analysis (evidence-based)")
    lines.append("")
    lines.append("### Q05 — expected `ZPOL-DL-02` (ranks: dense=miss, BM25=miss, hybrid=miss, hybrid+CE=miss)")
    lines.append("")
    lines.append("- **Expected document:** `ZPOL-DL-02` — rider unreachable for 10 minutes; support attempts reassignment or cancellation with refund.")
    lines.append("- **Observed result:** The expected document is absent from all four top-10 lists. Dense/BM25 surface `ZPOL-DL-01` (delay compensation) and unrelated policies because the query contains generic delivery words but not the policy's key terms.")
    lines.append("- **Why it failed:** Vocabulary mismatch / missing exact term. The question says “delivery partner is not picking up calls”; the policy says “rider cannot be reached”. There is little lexical overlap (`delivery` appears, but the key signals `picking up calls`/`reached`/`reassignment` are not shared), and TF-IDF has no semantic synonymy.")
    lines.append("- **Which retriever fixes it:** None. (d) is identical to (c) because no cross-encoder was available; even a reranker could not help because the expected document is not in the hybrid top 10 candidate set.")
    lines.append("- **What could help:** Query rewriting/expansion (e.g., add “rider unreachable reassignment cancel refund”), an alias/synonym list, or a true semantic embedding model / cross-encoder with the candidate pool widened.")
    lines.append("")
    lines.append("### Q10 — expected `ZPOL-QL-01` (ranks: dense=miss, BM25=miss, hybrid=miss, hybrid+CE=miss)")
    lines.append("")
    lines.append("- **Expected document:** `ZPOL-QL-01` — quality complaints (spoiled, undercooked, foreign object) accepted within 2 hours with photo evidence.")
    lines.append("- **Observed result:** The expected document is absent from all four top-10 lists. Retrieved results are dominated by refund/cancellation/payment docs that share generic words; the expected quality policy is not surfaced.")
    lines.append("- **Why it failed:** Vocabulary mismatch. The question uses “dal was spoiled, until when can I complain?”; the policy uses “quality complaints” and lists “spoiled” but the query’s strongest tokens (`dal`, `complain`) do not appear in the policy text and the key evidence/time-window terms are not lexically aligned.")
    lines.append("- **Which retriever fixes it:** None. Hybrid/RRF cannot recover a document missed by both base rankers; (d) is identical to (c).")
    lines.append("- **What could help:** Query rewriting to include “quality complaint spoiled photo 2 hours”, synonym expansion, or semantic retrieval/reranking over a larger candidate pool.")
    lines.append("")
    lines.append("### Additional low-ranked case (for context)")
    lines.append("")
    lines.append("- **Q01 (`ZPOL-RF-01`, dense=8, BM25=8, hybrid=8, hybrid+CE=8):** “paneer roll ... compensated” mismatches the policy’s “wrong or missing items / refunds ... within 24 hours / photo of the delivered item”. The query lacks the policy's key terms (`wrong`, `missing`, `photo`, `24 hours`) and uses “compensated” not present in the policy. A query rewrite or semantic model could help; current lexical methods rank it outside top 3.")
    lines.append("- **Q08 (`ZPOL-AC-01`, dense=1, BM25=miss, hybrid=1, hybrid+CE=1):** every query token is out of the TF-IDF vocabulary, so dense similarity is zero for all documents and deterministic doc_id tie-breaking places `ZPOL-AC-01` first; this is an artefact of tie-breaking, not semantic matching. BM25 correctly returns no positive-scoring document. This shows why lexical metrics need qualitative inspection.")
    lines.append("")
    lines.append("## Interpretation and limitations")
    lines.append("")
    lines.append("- Dense TF-IDF and BM25 are lexical baselines; they work well when the question shares policy tokens/IDs (e.g., Q13/Q14) but fail on paraphrases (Q05/Q10).")
    lines.append("- Hybrid RRF improves/ stabilises some borderline cases (e.g., Q03 moves to rank 2) but cannot surface documents absent from both base top-10 lists.")
    lines.append("- Retriever (d) is **identical to (c)** because no local cross-encoder was available/runnable; this is an environment limitation, not a measured reranking improvement.")
    lines.append("- Small corpus (18 docs) and 16 golden questions mean metrics are directional, not statistically robust. Q08 is a tie-break artefact (OOV query) and should not be read as strong dense retrieval.")
    lines.append("- No D4 guardrails, RAG answering, or answer evaluation is implemented.")
    lines.append("")
    return "\n".join(lines) + "\n"
