"""Tests for Part D Task D4: grounded answers + similarity-threshold guardrail."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.grounded_answers import (
    BEST_RETRIEVER,
    GENERATION_BACKEND,
    PROMPT_INSTRUCTION,
    REFUSAL_TEXT,
    THRESHOLDS,
    answer,
    build_rag_prompt,
    deterministic_stub_generate,
    evaluate_thresholds,
    load_oos_questions,
    load_prompt_template,
    retrieve_hybrid_rrf,
    top_dense_similarity_from_collection,
)
from app.retrieval_evaluation import BM25Index, DenseTfidfRetriever, evaluate_retrievers, load_golden_questions
from app.retrieval_index import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_SOURCE_PATH,
    build_policy_chunks,
    build_retrieval_index,
    distance_to_similarity,
    load_policy_documents,
    open_retrieval_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"
OOS_PATH = PROJECT_ROOT / "data" / "oos_questions.json"
PROMPT_PATH = PROJECT_ROOT / "prompts" / "rag_answer.txt"


@pytest.fixture(scope="module")
def docs():
    return load_policy_documents(DEFAULT_SOURCE_PATH)


@pytest.fixture(scope="module")
def dense(docs):
    return DenseTfidfRetriever(docs)


@pytest.fixture(scope="module")
def bm25(docs):
    return BM25Index(docs)


@pytest.fixture(scope="module")
def golden():
    return load_golden_questions(GOLDEN_PATH)


@pytest.fixture(scope="module")
def oos():
    return load_oos_questions(OOS_PATH)


def test_prompt_template_has_required_role_instruction_and_placeholders():
    text = load_prompt_template(PROMPT_PATH)
    assert "policy assistant" in text.lower()
    assert PROMPT_INSTRUCTION in text
    assert "{context}" in text
    assert "{question}" in text


def test_build_rag_prompt_inserts_context_and_question(dense, bm25):
    question = "How long until my cancelled order's money comes back?"
    sources = retrieve_hybrid_rrf(question, dense=dense, bm25=bm25, top_k=3)
    prompt = build_rag_prompt(question, sources, template_path=PROMPT_PATH)
    assert PROMPT_INSTRUCTION in prompt
    assert "policy assistant" in prompt.lower()
    assert question in prompt
    # context must include retrieved policy doc IDs and texts
    for src in sources:
        assert f"[{src.doc_id}]" in prompt
        assert src.text in prompt
    assert sources[0].doc_id == "ZPOL-PY-01"  # actual hybrid-rrf top result for this query


def test_stub_returns_top_retrieved_policy_text_verbatim(dense, bm25):
    question = "How long until my cancelled order's money comes back?"
    sources = retrieve_hybrid_rrf(question, dense=dense, bm25=bm25, top_k=3)
    prompt = build_rag_prompt(question, sources, template_path=PROMPT_PATH)
    out = deterministic_stub_generate(prompt, sources)
    assert out == sources[0].text
    # top retrieved policy is ZPOL-PY-01 for this lexical query under hybrid RRF
    assert sources[0].doc_id == "ZPOL-PY-01"
    assert out.startswith("ZPOL-PY-01:")


def test_answer_preserves_retrieved_source_doc_ids(dense, bm25):
    idx = open_retrieval_index(persist_directory=DEFAULT_CHROMA_DIR, source_path=DEFAULT_SOURCE_PATH)
    try:
        result = answer("How long until my cancelled order's money comes back?", threshold=0.0, dense=dense, bm25=bm25, chroma_index=idx, prompt_path=PROMPT_PATH)
    finally:
        idx.close()
    assert result.refused is False
    # Must preserve actual D3 hybrid RRF ordering/source IDs for the same query.
    expected = retrieve_hybrid_rrf("How long until my cancelled order's money comes back?", dense=dense, bm25=bm25, top_k=10)
    assert [s.doc_id for s in result.sources] == [s.doc_id for s in expected]
    assert [s.text for s in result.sources] == [s.text for s in expected]
    assert result.sources[0].text == result.answer
    assert result.retriever == BEST_RETRIEVER
    assert result.generation_backend == GENERATION_BACKEND


def test_similarity_uses_one_minus_distance_from_chroma_collection(tmp_path):
    # Build an isolated index so we can inspect distance->similarity without touching real store.
    build = build_retrieval_index(persist_directory=tmp_path / "chroma", source_path=DEFAULT_SOURCE_PATH, collection_name="d4_sim_test")
    idx = open_retrieval_index(persist_directory=tmp_path / "chroma", source_path=DEFAULT_SOURCE_PATH, collection_name="d4_sim_test")
    try:
        question = "How long until my cancelled order's money comes back?"
        emb = idx.embedder.embed_query(question)
        res = idx.collection.query(query_embeddings=[emb.tolist()], n_results=1, include=["distances"])
        distance = float(res["distances"][0][0])
        expected = distance_to_similarity(distance)
        got = top_dense_similarity_from_collection(idx, question)
        assert got == pytest.approx(expected)
        assert got == pytest.approx(1.0 - distance)
        assert build.collection.count() == 18
        assert idx.collection.count() == 18
    finally:
        idx.close()


def test_below_threshold_refuses_and_at_threshold_answers(dense, bm25, tmp_path):
    build_retrieval_index(persist_directory=tmp_path / "chroma", source_path=DEFAULT_SOURCE_PATH, collection_name="d4_gate")
    idx = open_retrieval_index(persist_directory=tmp_path / "chroma", source_path=DEFAULT_SOURCE_PATH, collection_name="d4_gate")
    try:
        question = "How long until my cancelled order's money comes back?"
        sim = top_dense_similarity_from_collection(idx, question)
        refused = answer(question, threshold=sim + 0.000001, dense=dense, bm25=bm25, chroma_index=idx, prompt_path=PROMPT_PATH)
        answered = answer(question, threshold=sim, dense=dense, bm25=bm25, chroma_index=idx, prompt_path=PROMPT_PATH)
        assert refused.refused is True
        assert refused.answer == REFUSAL_TEXT
        assert answered.refused is False
        assert answered.answer != REFUSAL_TEXT
    finally:
        idx.close()


def test_refused_question_does_not_invoke_answer_generation(dense, bm25, tmp_path, monkeypatch):
    build_retrieval_index(persist_directory=tmp_path / "chroma", source_path=DEFAULT_SOURCE_PATH, collection_name="d4_no_gen")
    idx = open_retrieval_index(persist_directory=tmp_path / "chroma", source_path=DEFAULT_SOURCE_PATH, collection_name="d4_no_gen")
    called = {"count": 0}

    def boom(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("generation should not be called on refusal")

    monkeypatch.setattr("app.grounded_answers.deterministic_stub_generate", boom)
    monkeypatch.setattr("app.grounded_answers.retrieve_hybrid_rrf", boom)
    monkeypatch.setattr("app.grounded_answers.build_rag_prompt", boom)
    try:
        result = answer("What is the capital of France?", threshold=0.99, dense=dense, bm25=bm25, chroma_index=idx, prompt_path=PROMPT_PATH)
    finally:
        idx.close()
    assert result.refused is True
    assert result.answer == REFUSAL_TEXT
    assert called["count"] == 0
    assert result.sources == tuple()
    assert result.prompt is None


def test_oos_questions_file_has_required_mix_and_is_unanswerable_by_corpus_text(oos):
    assert len(oos) == 8
    near = [q for q in oos if q.kind == "near_domain"]
    far = [q for q in oos if q.kind == "far_domain"]
    assert len(near) >= 3
    assert len(far) >= 3
    # verify none are genuinely answered by corpus: no policy text contains the key
    # OOS-specific facts/asks (manual semantic guard by explicit forbidden markers).
    corpus = " ".join(json.loads(Path(DEFAULT_SOURCE_PATH).read_text(encoding="utf-8"))[i]["text"].lower() for i in range(18))
    forbidden = [
        "london", "outside india", "schedule", "tomorrow morning", "monthly", "pro plus", "subscription",
        "split one food order payment", "france", "fifa world cup", "photosynthesis", "square root",
    ]
    for q in oos:
        ql = q.question.lower()
        assert any(marker in ql for marker in forbidden)
    for marker in forbidden:
        assert marker not in corpus


def test_evaluate_thresholds_covers_all_questions_and_exact_six_thresholds():
    result = evaluate_thresholds()
    rows = result["rows"]
    assert [row.threshold for row in rows] == list(THRESHOLDS)
    assert len(rows) == 6
    assert all(row.golden_total == 16 for row in rows)
    assert all(row.oos_total == 8 for row in rows)
    assert all(row.combined_total == 24 for row in rows)
    assert len(result["golden_similarities"]) == 16
    assert len(result["oos_similarities"]) == 8


def test_combined_rate_math_and_tie_breaking():
    result = evaluate_thresholds()
    for row in result["rows"]:
        assert row.combined_correct == row.golden_answered + row.oos_refused
        assert row.combined_correct_rate == pytest.approx(row.combined_correct / row.combined_total)
        assert row.golden_answered_share == pytest.approx(row.golden_answered / row.golden_total)
        assert row.oos_refusal_share == pytest.approx(row.oos_refused / row.oos_total)
    # explicit tie-break check: if rates tie, lower threshold wins.
    rows = result["rows"]
    best = result["selected_row"]
    tied = [r for r in rows if r.combined_correct_rate == best.combined_correct_rate]
    assert best.threshold == min(r.threshold for r in tied)
    # and best is max rate overall
    assert best.combined_correct_rate == max(r.combined_correct_rate for r in rows)


def test_selected_threshold_matches_observed_sweep():
    result = evaluate_thresholds()
    # With current corpus/OOS set, 0.25 gives 6/16 golden answered + 7/8 OOS refused = 13/24.
    assert result["selected_threshold"] == 0.25
    best = result["selected_row"]
    assert (best.golden_answered, best.oos_refused, best.combined_correct) == (6, 7, 13)


def test_d2_chroma_collection_not_mutated_by_d4(tmp_path):
    # work on an isolated copy to prove no mutation; also verify real store count unchanged after evaluate.
    real = open_retrieval_index(persist_directory=DEFAULT_CHROMA_DIR, source_path=DEFAULT_SOURCE_PATH)
    try:
        before_count = real.collection.count()
        before = real.collection.get(include=["documents", "metadatas", "embeddings"])
    finally:
        real.close()

    # run evaluation against real store
    evaluate_thresholds()

    real2 = open_retrieval_index(persist_directory=DEFAULT_CHROMA_DIR, source_path=DEFAULT_SOURCE_PATH)
    try:
        after_count = real2.collection.count()
        after = real2.collection.get(include=["documents", "metadatas", "embeddings"])
    finally:
        real2.close()

    assert before_count == after_count == 18
    assert before["ids"] == after["ids"]
    assert before["documents"] == after["documents"]
    assert before["metadatas"] == after["metadatas"]


def test_d3_evaluation_outputs_unchanged():
    # D4 must not change D3 retrieval/ranking/metrics.
    result = evaluate_retrievers()
    metrics = {m.retriever: m for m in result["metrics"]}
    assert metrics["dense_tfidf_cosine"].hit_rate_at_3 == pytest.approx(0.8125)
    assert metrics["dense_tfidf_cosine"].mrr == pytest.approx(0.6432291666666666)
    assert metrics["bm25"].hit_rate_at_3 == pytest.approx(0.75)
    assert metrics["bm25"].mrr == pytest.approx(0.6223958333333334)
    assert metrics["hybrid_rrf_k60"].hit_rate_at_3 == pytest.approx(0.8125)
    assert metrics["hybrid_rrf_k60"].mrr == pytest.approx(0.6536458333333334)
    assert metrics["hybrid_rrf_then_cross_encoder"].mrr == metrics["hybrid_rrf_k60"].mrr
    assert metrics["hybrid_rrf_then_cross_encoder"].hit_rate_at_3 == metrics["hybrid_rrf_k60"].hit_rate_at_3
    assert "No local cross-encoder was available or runnable" in result["cross_encoder_note"]
    # ranking table shape unchanged
    assert len(result["rows"]) == 16
