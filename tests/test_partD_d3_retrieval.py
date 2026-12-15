"""Tests for Part D Task 3: retrieval strategies and measurement."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.retrieval_evaluation import (
    CROSS_ENCODER_MODEL,
    DENSE_BACKEND,
    HIT_RATE_AT,
    RRF_K,
    TOP_K,
    BM25Index,
    DenseTfidfRetriever,
    RetrievalHit,
    build_metrics,
    evaluate_retrievers,
    hit_rate_at_k,
    load_golden_questions,
    mean_reciprocal_rank,
    rank_of,
    reciprocal_rank_fusion,
    render_markdown_report,
    tokenize_for_bm25,
)
from app.retrieval_index import load_policy_documents, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
GOLDEN = DATA / "golden_set.json"
CORPUS = DATA / "help_center.json"


@pytest.fixture(scope="module")
def documents():
    return load_policy_documents(CORPUS)


@pytest.fixture(scope="module")
def golden():
    return load_golden_questions(GOLDEN)


@pytest.fixture(scope="module")
def result():
    return evaluate_retrievers(source_path=CORPUS, golden_path=GOLDEN, top_k=TOP_K)


# --- tokenisation / BM25 ---

def test_tokenize_for_bm25_required_example():
    assert tokenize_for_bm25("ZPOL-GC-04") == ["zpol", "gc", "04"]


def test_tokenize_for_bm25_lowercases_and_splits():
    assert tokenize_for_bm25("UPI debited, order #12!") == ["upi", "debited", "order", "12"]
    assert tokenize_for_bm25("") == []


def test_tokenize_for_bm25_rejects_non_string():
    with pytest.raises(TypeError):
        tokenize_for_bm25(None)  # type: ignore[arg-type]


def test_bm25_returns_only_positive_scores(documents):
    bm25 = BM25Index(documents)
    # query with no overlap should return empty (no positive scores)
    hits = bm25.search("zzzz qqqq xxxx")
    assert hits == []
    # normal query returns positive scores only
    hits = bm25.search("refund cancelled order")
    assert hits
    assert all(hit.score > 0 for hit in hits)


def test_bm25_ranking_desc_and_tie_break_by_doc_id():
    # Construct a tiny corpus where two docs tie on score.
    from app.retrieval_index import PolicyDocument

    docs = [
        PolicyDocument(doc_id="ZPOL-AA-02", text="alpha beta", category="refund"),
        PolicyDocument(doc_id="ZPOL-AA-01", text="alpha beta", category="refund"),
        PolicyDocument(doc_id="ZPOL-AA-03", text="gamma", category="refund"),
    ]
    bm25 = BM25Index(docs)
    hits = bm25.search("alpha beta", top_k=10)
    assert [h.doc_id for h in hits] == ["ZPOL-AA-01", "ZPOL-AA-02"]
    assert hits[0].score == pytest.approx(hits[1].score)
    assert hits[0].rank == 1 and hits[1].rank == 2


def test_bm25_top_10_limit(documents):
    bm25 = BM25Index(documents)
    hits = bm25.search("order refund payment delivery account", top_k=10)
    assert len(hits) <= 10
    # ranks are 1-based contiguous
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_bm25_uses_indexed_strings(documents):
    bm25 = BM25Index(documents)
    # ID token should be searchable because indexed string includes it.
    hits = bm25.search("ZPOL-GC-04", top_k=10)
    assert hits[0].doc_id == "ZPOL-GC-04"


# --- dense ---

def test_dense_returns_top_10_and_preserves_ids(documents):
    dense = DenseTfidfRetriever(documents)
    hits = dense.search("refund for cancelled order", top_k=10)
    assert len(hits) == 10
    assert [h.rank for h in hits] == list(range(1, 11))
    ids = {d.doc_id for d in documents}
    assert all(h.doc_id in ids for h in hits)
    # no duplicates
    assert len({h.doc_id for h in hits}) == 10


def test_dense_is_deterministic(documents):
    dense = DenseTfidfRetriever(documents)
    q = "How long until my cancelled order's money comes back?"
    a = dense.search(q, top_k=10)
    b = dense.search(q, top_k=10)
    assert [(h.doc_id, h.score, h.rank) for h in a] == [(h.doc_id, h.score, h.rank) for h in b]


# --- RRF ---

def test_rrf_k_is_exactly_60():
    hits = [RetrievalHit("A", 1.0, 1)]
    with pytest.raises(ValueError, match="k=60"):
        reciprocal_rank_fusion([hits], k=10)


def test_rrf_formula_and_absent_documents():
    dense = [RetrievalHit("A", 0.9, 1), RetrievalHit("B", 0.8, 2)]
    bm25 = [RetrievalHit("B", 5.0, 1), RetrievalHit("C", 4.0, 2)]
    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=10)
    scores = {h.doc_id: h.score for h in fused}
    assert scores["A"] == pytest.approx(1 / (60 + 1))
    assert scores["B"] == pytest.approx(1 / (60 + 2) + 1 / (60 + 1))
    assert scores["C"] == pytest.approx(1 / (60 + 2))
    # B should rank first
    assert fused[0].doc_id == "B"
    # all present
    assert set(scores) == {"A", "B", "C"}


def test_rrf_deterministic_tie_break():
    # A gets rank1 in dense, B gets rank1 in bm25 -> same score, tie break by doc_id
    dense = [RetrievalHit("ZPOL-B-01", 0.9, 1)]
    bm25 = [RetrievalHit("ZPOL-A-01", 5.0, 1)]
    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=10)
    assert fused[0].score == pytest.approx(fused[1].score)
    assert [h.doc_id for h in fused] == ["ZPOL-A-01", "ZPOL-B-01"]


def test_rrf_top_10_limit():
    dense = [RetrievalHit(f"D{i:02d}", 1.0, i) for i in range(1, 12)]
    bm25 = [RetrievalHit(f"B{i:02d}", 1.0, i) for i in range(1, 12)]
    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=10)
    assert len(fused) == 10
    assert [h.rank for h in fused] == list(range(1, 11))


# --- rank / metrics ---

def test_rank_of_and_miss():
    hits = [RetrievalHit("A", 1.0, 1), RetrievalHit("B", 0.5, 2)]
    assert rank_of(hits, "A") == 1
    assert rank_of(hits, "B") == 2
    assert rank_of(hits, "C") is None


def test_hit_rate_and_mrr():
    ranks = [1, 2, 3, 4, None]
    assert hit_rate_at_k(ranks, k=3) == pytest.approx(3 / 5)
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.5 + 1 / 3 + 0.25 + 0) / 5)


def test_metric_edge_cases():
    assert hit_rate_at_k([1, None, 5], k=3) == pytest.approx(1 / 3)
    assert mean_reciprocal_rank([None, None]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        hit_rate_at_k([], k=3)
    with pytest.raises(ValueError):
        mean_reciprocal_rank([])


# --- golden set / full evaluation ---

def test_golden_set_has_16_questions(golden):
    assert len(golden) == 16
    assert len({q.question_id for q in golden}) == 16
    assert all(q.expected_doc_id.startswith("ZPOL-") for q in golden)


def test_evaluate_all_16_questions(result):
    rows = result["rows"]
    assert len(rows) == 16
    assert [r.question_id for r in rows] == [f"Q{i:02d}" for i in range(1, 17)]
    # all four rank fields present
    for row in rows:
        for field in ["dense_rank", "bm25_rank", "hybrid_rank", "hybrid_ce_rank"]:
            value = getattr(row, field)
            assert value is None or (isinstance(value, int) and 1 <= value <= 10)


def test_expected_rank_table_values(result):
    # Pin the actual measured ranks so accidental logic changes are visible.
    rows = {r.question_id: r for r in result["rows"]}
    expected = {
        "Q01": (8, 8, 8, 8),
        "Q02": (3, 3, 3, 3),
        "Q03": (3, 1, 2, 2),
        "Q04": (1, 1, 1, 1),
        "Q05": (None, None, None, None),
        "Q06": (2, 1, 1, 1),
        "Q07": (1, 2, 2, 2),
        "Q08": (1, None, 1, 1),
        "Q09": (1, 1, 1, 1),
        "Q10": (None, None, None, None),
        "Q11": (2, 2, 2, 2),
        "Q12": (1, 1, 1, 1),
        "Q13": (1, 1, 1, 1),
        "Q14": (1, 1, 1, 1),
        "Q15": (2, 2, 2, 2),
        "Q16": (1, 1, 1, 1),
    }
    assert set(rows) == set(expected)
    for qid, (d, b, h, c) in expected.items():
        row = rows[qid]
        assert (row.dense_rank, row.bm25_rank, row.hybrid_rank, row.hybrid_ce_rank) == (d, b, h, c)


def test_metrics_match_rank_table(result):
    rows = result["rows"]
    metrics = {m.retriever: m for m in result["metrics"]}
    checks = [
        ("dense_tfidf_cosine", "dense_rank"),
        ("bm25", "bm25_rank"),
        ("hybrid_rrf_k60", "hybrid_rank"),
        ("hybrid_rrf_then_cross_encoder", "hybrid_ce_rank"),
    ]
    for name, field in checks:
        ranks = [getattr(r, field) for r in rows]
        expected_hr = hit_rate_at_k(ranks, k=HIT_RATE_AT)
        expected_mrr = mean_reciprocal_rank(ranks)
        m = metrics[name]
        assert m.hit_rate_at_3 == pytest.approx(expected_hr)
        assert m.mrr == pytest.approx(expected_mrr)
        assert m.hits_at_3 == sum(1 for r in ranks if r is not None and r <= 3)
        assert m.total_questions == 16


def test_cross_encoder_fallback_is_identical_and_candidate_preserving(result):
    assert CROSS_ENCODER_MODEL is None
    assert "identical" in str(result["cross_encoder_note"]).lower()
    for row in result["rows"]:
        assert row.hybrid_ce_rank == row.hybrid_rank
        assert row.hybrid_ce_top10 == row.hybrid_top10
        # candidate preservation: CE top10 is exactly hybrid top10
        assert set(row.hybrid_ce_top10).issubset(set(row.hybrid_top10))
        assert len(row.hybrid_ce_top10) == len(row.hybrid_top10)


def test_dense_backend_is_tfidf_fallback(result):
    assert result["dense_backend"] == DENSE_BACKEND == "tfidf_cosine_fallback"
    assert "not a semantic sentence-embedding model" in result["dense_backend_note"].lower()
    assert "TF-IDF" in str(result["dense_embedder_description"])


def test_rrf_k_is_60(result):
    assert result["rrf_k"] == RRF_K == 60


def test_report_contains_required_sections(result):
    report = render_markdown_report(result)
    assert "# Part D D3: Retrieval Strategies and Measurement" in report
    assert "Dense retrieval" in report
    assert "BM25 keyword retrieval" in report
    assert "Reciprocal Rank Fusion" in report
    assert "cross-encoder" in report.lower()
    assert "k=60" in report
    assert "re.findall" in report
    assert "Hit Rate@3" in report
    assert "MRR" in report
    assert "Failure analysis" in report
    # all 16 question IDs present
    for i in range(1, 17):
        assert f"| Q{i:02d} |" in report
    # four retriever columns
    assert "Dense (TF-IDF cosine)" in report
    assert "| BM25 |" in report
    assert "Hybrid RRF (k=60)" in report
    assert "Hybrid + cross-encoder" in report
    # miss shown
    assert "| miss |" in report


def test_source_corpus_and_golden_not_mutated():
    before_corpus = sha256_file(CORPUS)
    before_golden = sha256_file(GOLDEN)
    before_corpus_bytes = CORPUS.read_bytes()
    before_golden_bytes = GOLDEN.read_bytes()
    evaluate_retrievers(source_path=CORPUS, golden_path=GOLDEN)
    assert sha256_file(CORPUS) == before_corpus
    assert sha256_file(GOLDEN) == before_golden
    assert CORPUS.read_bytes() == before_corpus_bytes
    assert GOLDEN.read_bytes() == before_golden_bytes


def test_d2_index_store_not_modified_by_evaluation():
    # D2 store may or may not exist; evaluation must not touch it.
    store = PROJECT_ROOT / "chroma_store"
    before = None
    if store.exists():
        before = sorted((str(p.relative_to(store)), p.stat().st_size) for p in store.rglob("*") if p.is_file())
    evaluate_retrievers(source_path=CORPUS, golden_path=GOLDEN)
    after = None
    if store.exists():
        after = sorted((str(p.relative_to(store)), p.stat().st_size) for p in store.rglob("*") if p.is_file())
    assert before == after


def test_reproducible_evaluation():
    a = evaluate_retrievers(source_path=CORPUS, golden_path=GOLDEN)
    b = evaluate_retrievers(source_path=CORPUS, golden_path=GOLDEN)
    a_rows = [(r.question_id, r.dense_rank, r.bm25_rank, r.hybrid_rank, r.hybrid_ce_rank) for r in a["rows"]]
    b_rows = [(r.question_id, r.dense_rank, r.bm25_rank, r.hybrid_rank, r.hybrid_ce_rank) for r in b["rows"]]
    assert a_rows == b_rows
    a_metrics = [(m.retriever, m.hit_rate_at_3, m.mrr) for m in a["metrics"]]
    b_metrics = [(m.retriever, m.hit_rate_at_3, m.mrr) for m in b["metrics"]]
    assert a_metrics == b_metrics
