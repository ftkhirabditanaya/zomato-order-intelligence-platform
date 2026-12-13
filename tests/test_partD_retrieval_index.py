"""Focused D2 tests: corpus, chunking, TF-IDF vectors, cosine Chroma, queries."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.retrieval_index import (
    CATEGORY_BY_PREFIX,
    CHUNK_SIZE,
    COLLECTION_NAME,
    COSINE_SPACE,
    DEFAULT_SOURCE_PATH,
    EMBEDDING_BACKEND,
    EXPECTED_DOCUMENT_COUNT,
    KNOWN_CATEGORIES,
    InvalidEmbeddingError,
    PolicyDocument,
    RetrievalIndexError,
    TfidfEmbedder,
    UnknownPolicyCategoryError,
    build_indexed_string,
    build_policy_chunks,
    build_retrieval_index,
    category_from_doc_id,
    collection_space,
    cosine_similarity,
    distance_to_similarity,
    load_policy_documents,
    measure_corpus,
    open_retrieval_index,
    query_index,
    recursive_character_split,
    sha256_file,
    validate_embeddings,
    verify_persisted_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
REPORT = PROJECT_ROOT / "reports" / "partD_support_assistant.md"
README = PROJECT_ROOT / "README.md"
DEMO_QUERY = (
    "My order was cancelled before the restaurant accepted it, "
    "when will I get my refund?"
)
EXPECTED_IDS = (
    "ZPOL-RF-01",
    "ZPOL-RF-02",
    "ZPOL-RF-03",
    "ZPOL-DL-01",
    "ZPOL-DL-02",
    "ZPOL-PY-01",
    "ZPOL-PY-02",
    "ZPOL-AC-01",
    "ZPOL-AC-02",
    "ZPOL-QL-01",
    "ZPOL-QL-02",
    "ZPOL-PR-01",
    "ZPOL-PR-02",
    "ZPOL-SF-01",
    "ZPOL-SF-02",
    "ZPOL-GC-04",
    "ZPOL-RP-07",
    "ZPOL-RP-09",
)


@pytest.fixture(scope="module")
def documents() -> list[PolicyDocument]:
    return load_policy_documents(DEFAULT_SOURCE_PATH)


@pytest.fixture(scope="module")
def chunks(documents: list[PolicyDocument]):
    return build_policy_chunks(documents)


@pytest.fixture(scope="module")
def built(tmp_path_factory, documents, chunks):
    directory = tmp_path_factory.mktemp("d2_built") / "store"
    index = build_retrieval_index(directory, documents=documents, chunks=chunks)
    yield index
    index.close()


# ---------- source corpus ----------


def test_loads_all_eighteen_policy_documents(documents: list[PolicyDocument]) -> None:
    assert len(documents) == EXPECTED_DOCUMENT_COUNT == 18
    assert tuple(document.doc_id for document in documents) == EXPECTED_IDS


def test_document_ids_are_unique(documents: list[PolicyDocument]) -> None:
    ids = [document.doc_id for document in documents]
    assert len(ids) == len(set(ids)) == 18


def test_all_policy_texts_are_non_empty(documents: list[PolicyDocument]) -> None:
    assert all(isinstance(document.text, str) and document.text.strip() for document in documents)
    assert all(isinstance(document.doc_id, str) and document.doc_id.strip() for document in documents)


def test_no_expected_document_is_missing(documents: list[PolicyDocument]) -> None:
    assert {document.doc_id for document in documents} == set(EXPECTED_IDS)


def test_indexed_string_is_exactly_id_colon_space_text(documents: list[PolicyDocument]) -> None:
    for document in documents:
        expected = f"{document.doc_id}: {document.text}"
        assert document.indexed_text == expected
        assert document.indexed_text == build_indexed_string(document.doc_id, document.text)
        assert document.doc_id in document.indexed_text
        assert document.text in document.indexed_text


def test_category_mapping_covers_documented_prefixes() -> None:
    expected = {
        "RF": "refund",
        "DL": "delivery_delay",
        "PY": "payment",
        "AC": "account",
        "QL": "food_quality",
        "PR": "promotion",
        "SF": "safety",
        "GC": "gift_card",
        "RP": "restaurant_partner",
    }
    assert CATEGORY_BY_PREFIX == expected
    assert KNOWN_CATEGORIES == set(expected.values())


def test_category_metadata_has_nine_distinct_categories(documents: list[PolicyDocument]) -> None:
    assert {document.category for document in documents} == KNOWN_CATEGORIES
    for document in documents:
        assert document.category == category_from_doc_id(document.doc_id)


@pytest.mark.parametrize("doc_id", ["ZPOL-ZZ-01", "ZPOL-XX-99", "XYZ-RF-01"])
def test_unknown_category_prefix_is_rejected(doc_id: str) -> None:
    with pytest.raises(UnknownPolicyCategoryError):
        category_from_doc_id(doc_id)


@pytest.mark.parametrize("doc_id", ["", "ZPOL-RF", "zpol-rf-01", "ZPOL-RF-01-extra"])
def test_malformed_policy_id_is_rejected(doc_id: str) -> None:
    with pytest.raises(UnknownPolicyCategoryError):
        category_from_doc_id(doc_id)


def _write_policies(path: Path, payload: list[dict[str, str]]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_loading_rejects_duplicate_ids(tmp_path: Path) -> None:
    source = json.loads(DEFAULT_SOURCE_PATH.read_text(encoding="utf-8"))
    source[1]["doc_id"] = source[0]["doc_id"]
    path = _write_policies(tmp_path / "duplicate.json", source)
    with pytest.raises(RetrievalIndexError, match="duplicate"):
        load_policy_documents(path)


def test_loading_rejects_empty_policy_text(tmp_path: Path) -> None:
    source = json.loads(DEFAULT_SOURCE_PATH.read_text(encoding="utf-8"))
    source[0]["text"] = ""
    path = _write_policies(tmp_path / "empty.json", source)
    with pytest.raises(RetrievalIndexError, match="empty text"):
        load_policy_documents(path)


def test_loading_rejects_wrong_document_count(tmp_path: Path) -> None:
    source = json.loads(DEFAULT_SOURCE_PATH.read_text(encoding="utf-8"))[:-1]
    path = _write_policies(tmp_path / "short.json", source)
    with pytest.raises(RetrievalIndexError, match="expected 18"):
        load_policy_documents(path)


def test_build_indexed_string_rejects_empty_values() -> None:
    with pytest.raises(ValueError):
        build_indexed_string("", "text")
    with pytest.raises(ValueError):
        build_indexed_string("ZPOL-RF-01", " ")


# ---------- chunking + measured lengths ----------


def test_chunk_size_is_three_hundred() -> None:
    assert CHUNK_SIZE == 300


def test_every_policy_remains_exactly_one_chunk(chunks) -> None:
    assert len(chunks) == 18
    assert all(chunk.chunk_count == 1 for chunk in chunks)
    assert all(chunk.chunk_index == 0 for chunk in chunks)
    assert all(chunk.id == chunk.doc_id for chunk in chunks)


def test_single_chunk_text_equals_indexed_string(documents, chunks) -> None:
    by_id = {chunk.doc_id: chunk for chunk in chunks}
    for document in documents:
        assert by_id[document.doc_id].text == document.indexed_text
        assert by_id[document.doc_id].category == document.category


def test_chunk_count_equals_document_count(documents, chunks) -> None:
    assert len(chunks) == len(documents) == 18
    assert {chunk.doc_id for chunk in chunks} == {document.doc_id for document in documents}


def test_recursive_splitter_short_text_is_unchanged() -> None:
    text = "ZPOL-RF-01: Refunds are approved within 24 hours."
    assert recursive_character_split(text) == [text]


def test_recursive_splitter_rejects_empty_text() -> None:
    assert recursive_character_split("") == []


def test_recursive_splitter_long_text_has_multiple_bounded_chunks() -> None:
    text = "A short sentence. " * 80
    result = recursive_character_split(text, chunk_size=300)
    assert len(result) > 1
    assert all(0 < len(chunk) <= 300 for chunk in result)
    assert "".join(result) == text


def test_recursive_splitter_forces_an_unbroken_long_word_to_fit() -> None:
    text = "x" * 700
    result = recursive_character_split(text, chunk_size=300)
    assert [len(chunk) for chunk in result] == [300, 300, 100]
    assert "".join(result) == text


@pytest.mark.parametrize("size", [0, -1, 1.5, "300"])
def test_recursive_splitter_rejects_invalid_chunk_sizes(size) -> None:
    with pytest.raises((TypeError, ValueError)):
        recursive_character_split("some text", chunk_size=size)  # type: ignore[arg-type]


def test_measured_maximum_lengths_match_actual_corpus(documents, chunks) -> None:
    measurements = measure_corpus(documents, chunks)
    actual_text = max(len(document.text) for document in documents)
    actual_indexed = max(len(document.indexed_text) for document in documents)
    actual_chunk = max(len(chunk.text) for chunk in chunks)
    assert measurements.document_count == 18
    assert measurements.max_policy_text_length == actual_text == 130
    assert measurements.max_indexed_string_length == actual_indexed == 142
    assert measurements.max_chunk_length == actual_chunk == 142
    assert measurements.chunk_size == 300
    assert measurements.chunk_count == 18
    assert measurements.all_documents_single_chunk is True


def test_measurements_recompute_for_a_synthetic_corpus() -> None:
    document = PolicyDocument(doc_id="ZPOL-RF-99", text="x" * 350, category="refund")
    synthetic_chunks = build_policy_chunks([document])
    measurements = measure_corpus([document], synthetic_chunks)
    assert measurements.max_policy_text_length == 350
    assert measurements.max_indexed_string_length == len(document.indexed_text) == 362
    assert measurements.chunk_count == len(synthetic_chunks) > 1
    assert measurements.all_documents_single_chunk is False


def test_multi_chunk_ids_and_metadata_are_stable() -> None:
    document = PolicyDocument(doc_id="ZPOL-RF-99", text="word " * 200, category="refund")
    synthetic_chunks = build_policy_chunks([document])
    assert len(synthetic_chunks) > 1
    assert [chunk.id for chunk in synthetic_chunks] == [
        f"ZPOL-RF-99::chunk-{position}" for position in range(len(synthetic_chunks))
    ]
    assert [chunk.chunk_index for chunk in synthetic_chunks] == list(range(len(synthetic_chunks)))
    assert all(chunk.chunk_count == len(synthetic_chunks) for chunk in synthetic_chunks)
    assert "".join(chunk.text for chunk in synthetic_chunks) == document.indexed_text


# ---------- embeddings ----------


def test_embedding_count_equals_document_count(built) -> None:
    embeddings = built.embedder.transform([chunk.text for chunk in built.chunks])
    assert embeddings.shape[0] == len(built.chunks) == 18
    assert built.embedding_dimension == embeddings.shape[1]


def test_embedding_dimension_is_consistent_and_reported(built) -> None:
    embeddings = built.embedder.transform([chunk.text for chunk in built.chunks])
    assert validate_embeddings(embeddings) == embeddings.shape[1] == built.embedding_dimension
    assert built.collection.metadata["embedding_dimension"] == built.embedding_dimension


def test_every_embedding_has_unit_length_within_tolerance(built) -> None:
    embeddings = built.embedder.transform([chunk.text for chunk in built.chunks])
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, rtol=0.0, atol=1e-6)
    assert np.max(np.abs(norms - 1.0)) <= 1e-6


def test_embeddings_are_finite(built) -> None:
    embeddings = built.embedder.transform([chunk.text for chunk in built.chunks])
    assert np.all(np.isfinite(embeddings))
    assert not np.isnan(embeddings).any()
    assert not np.isinf(embeddings).any()


def test_query_embedding_is_unit_length(built) -> None:
    vector = built.embedder.embed_query(DEMO_QUERY)
    assert abs(float(np.linalg.norm(vector)) - 1.0) <= 1e-6


def test_tfidf_transform_rejects_a_bare_string(built) -> None:
    with pytest.raises(TypeError):
        built.embedder.transform("not a sequence")  # type: ignore[arg-type]


def test_out_of_vocabulary_query_is_rejected_not_silently_zero(built) -> None:
    with pytest.raises(InvalidEmbeddingError, match="zero L2 norm"):
        built.embedder.embed_query("zzzzzzzzqqqqqqqq")


@pytest.mark.parametrize(
    "bad, kwargs, message",
    [
        ([[1.0, 0.0]], {"expected_count": 2}, "expected 2"),
        ([[1.0, 0.0], [1.0, 0.0]], {"expected_dimension": 3}, "dimension 3"),
        ([[1.0, 0.5], [0.0, 1.0]], {}, "unit L2"),
        ([[np.nan, 0.0], [1.0, 0.0]], {}, "NaN or infinite"),
        ([[np.inf, 0.0], [1.0, 0.0]], {}, "NaN or infinite"),
        ([[0.0, 0.0], [1.0, 0.0]], {}, "unit L2"),
        ([1.0, 0.0], {}, "2-D"),
        ([[1.0], [1.0, 2.0]], {}, "rectangular"),
        ([], {}, "2-D|non-empty"),
    ],
)
def test_invalid_embeddings_are_detected(bad, kwargs, message: str) -> None:
    with pytest.raises(InvalidEmbeddingError, match=message):
        validate_embeddings(bad, **kwargs)


def test_document_to_vector_order_is_aligned(built) -> None:
    expected = built.embedder.transform([chunk.text for chunk in built.chunks])
    data = built.collection.get(include=["embeddings"])
    stored = np.asarray(data["embeddings"], dtype=np.float64)
    id_to_position = {chunk.id: position for position, chunk in enumerate(built.chunks)}
    assert len(data["ids"]) == 18
    for row, chunk_id in enumerate(data["ids"]):
        source_chunk = id_to_position[chunk_id]
        assert cosine_similarity(stored[row], expected[source_chunk]) == pytest.approx(1.0, abs=1e-6)


# ---------- Chroma configuration + metadata ----------


def test_chroma_collection_is_explicitly_cosine(built) -> None:
    assert collection_space(built.collection) == COSINE_SPACE == "cosine"
    assert built.collection.configuration["hnsw"]["space"] == "cosine"


def test_collection_metadata_records_backend_and_dimension(built) -> None:
    metadata = built.collection.metadata
    assert metadata["embedding_backend"] == EMBEDDING_BACKEND == "tfidf"
    assert metadata["embedding_dimension"] == built.embedding_dimension
    assert metadata["chunk_size"] == CHUNK_SIZE


def test_collection_name_and_count(built) -> None:
    assert built.collection_name == COLLECTION_NAME
    assert built.collection.count() == 18


def test_collection_ids_match_source_chunks(built) -> None:
    ids = built.collection.get(include=["metadatas"])["ids"]
    assert len(ids) == len(set(ids)) == 18
    assert set(ids) == {chunk.id for chunk in built.chunks}


def test_collection_metadata_contains_category(built) -> None:
    data = built.collection.get(include=["metadatas"])
    assert len(data["metadatas"]) == 18
    assert all("category" in metadata for metadata in data["metadatas"])
    assert {metadata["category"] for metadata in data["metadatas"]} == KNOWN_CATEGORIES


def test_verification_reports_alignment(built) -> None:
    verification = verify_persisted_index(built)
    assert verification["count"] == 18
    assert verification["dimension"] == built.embedding_dimension


# ---------- distance/similarity + filtered queries ----------


@pytest.mark.parametrize(
    "distance, similarity",
    [(0.0, 1.0), (0.25, 0.75), (1.0, 0.0), (1.5, -0.5)],
)
def test_distance_to_similarity_is_one_minus_distance(distance: float, similarity: float) -> None:
    assert distance_to_similarity(distance) == pytest.approx(similarity)


def test_non_finite_distance_is_rejected() -> None:
    with pytest.raises(ValueError):
        distance_to_similarity(float("nan"))


def test_filtered_query_returns_only_refund_policies(built) -> None:
    hits = query_index(built, DEMO_QUERY, n_results=5, category="refund")
    assert hits
    assert all(hit.category == "refund" for hit in hits)
    assert {hit.doc_id for hit in hits} <= {"ZPOL-RF-01", "ZPOL-RF-02", "ZPOL-RF-03"}
    assert {hit.doc_id for hit in hits} == {"ZPOL-RF-01", "ZPOL-RF-02", "ZPOL-RF-03"}


def test_filtered_query_top_document_is_the_cancellation_refund_policy(built) -> None:
    hits = query_index(built, DEMO_QUERY, n_results=5, category="refund")
    assert hits[0].doc_id == "ZPOL-RF-02"
    assert hits[0].similarity > hits[1].similarity > hits[2].similarity


def test_chroma_distance_and_similarity_match_independent_cosine(built) -> None:
    hits = query_index(built, DEMO_QUERY, n_results=3, category="refund")
    query_vector = built.embedder.embed_query(DEMO_QUERY)
    data = built.collection.get(
        ids=[hit.chunk_id for hit in hits],
        include=["embeddings", "metadatas"],
    )
    by_id = {
        chunk_id: (embedding, metadata)
        for chunk_id, embedding, metadata in zip(
            data["ids"], data["embeddings"], data["metadatas"]
        )
    }
    for hit in hits:
        embedding, metadata = by_id[hit.chunk_id]
        expected_cosine = cosine_similarity(query_vector, np.asarray(embedding, dtype=np.float64))
        assert hit.similarity == pytest.approx(expected_cosine, abs=1e-5)
        assert hit.distance == pytest.approx(1.0 - expected_cosine, abs=1e-5)
        assert hit.doc_id == metadata["doc_id"]
        assert hit.category == metadata["category"]
        assert hit.similarity == pytest.approx(distance_to_similarity(hit.distance))


def test_query_is_deterministic(built) -> None:
    first = query_index(built, DEMO_QUERY, n_results=3, category="refund")
    second = query_index(built, DEMO_QUERY, n_results=3, category="refund")
    assert [(hit.chunk_id, hit.distance, hit.similarity) for hit in first] == [
        (hit.chunk_id, hit.distance, hit.similarity) for hit in second
    ]


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected(built, query: str) -> None:
    with pytest.raises(ValueError):
        query_index(built, query)


def test_unknown_category_filter_is_rejected(built) -> None:
    with pytest.raises(ValueError, match="unknown category"):
        query_index(built, DEMO_QUERY, category="not_a_category")


# ---------- rebuild, persistence, source immutability ----------


def test_rebuilding_is_idempotent(tmp_path: Path) -> None:
    first = build_retrieval_index(tmp_path / "store")
    try:
        first_ids = set(first.collection.get(include=["metadatas"])["ids"])
        first_hits = query_index(first, DEMO_QUERY, n_results=3, category="refund")
    finally:
        first.close()

    second = build_retrieval_index(tmp_path / "store")
    try:
        second_ids = set(second.collection.get(include=["metadatas"])["ids"])
        second_hits = query_index(second, DEMO_QUERY, n_results=3, category="refund")
        assert second.collection.count() == 18
    finally:
        second.close()

    assert first_ids == second_ids
    assert [(hit.chunk_id, hit.distance) for hit in first_hits] == [
        (hit.chunk_id, hit.distance) for hit in second_hits
    ]


def test_rebuild_removes_stale_records(tmp_path: Path) -> None:
    directory = tmp_path / "store"
    first = build_retrieval_index(directory)
    try:
        extra_vector = first.embedder.embed_query("refund cancelled order")
        first.collection.add(
            ids=["ZPOL-RF-99"],
            documents=["ZPOL-RF-99: stale synthetic policy"],
            embeddings=[extra_vector.tolist()],
            metadatas=[{"category": "refund", "doc_id": "ZPOL-RF-99",
                        "chunk_index": 0, "chunk_count": 1}],
        )
        assert first.collection.count() == 19
    finally:
        first.close()

    rebuilt = build_retrieval_index(directory)
    try:
        assert rebuilt.collection.count() == 18
        ids = rebuilt.collection.get(include=["metadatas"])["ids"]
        assert "ZPOL-RF-99" not in ids
        assert len(ids) == len(set(ids)) == 18
    finally:
        rebuilt.close()


def test_persisted_collection_reopens_and_queries(tmp_path: Path) -> None:
    directory = tmp_path / "store"
    first = build_retrieval_index(directory)
    try:
        expected = query_index(first, DEMO_QUERY, n_results=3, category="refund")
        dimension = first.embedding_dimension
    finally:
        first.close()

    reopened = open_retrieval_index(directory)
    try:
        assert reopened.collection.count() == 18
        assert reopened.embedding_dimension == dimension
        actual = query_index(reopened, DEMO_QUERY, n_results=3, category="refund")
        assert [(hit.chunk_id, hit.distance) for hit in actual] == [
            (hit.chunk_id, hit.distance) for hit in expected
        ]
        assert reopened.verification["count"] == 18
    finally:
        reopened.close()


def test_reopen_without_vectorizer_is_an_explicit_error(tmp_path: Path) -> None:
    directory = tmp_path / "store"
    index = build_retrieval_index(directory)
    index.close()
    (directory / "tfidf_vectorizer.joblib").unlink()
    with pytest.raises(FileNotFoundError):
        open_retrieval_index(directory)


def test_source_json_is_byte_immutable_after_build(tmp_path: Path) -> None:
    before_hash = sha256_file(DEFAULT_SOURCE_PATH)
    before_bytes = DEFAULT_SOURCE_PATH.read_bytes()
    index = build_retrieval_index(tmp_path / "store")
    index.close()
    assert sha256_file(DEFAULT_SOURCE_PATH) == before_hash
    assert DEFAULT_SOURCE_PATH.read_bytes() == before_bytes


def test_script_demonstration_uses_actual_values(tmp_path: Path) -> None:
    from scripts.partD_build_index import DEMO_CATEGORY, build_and_demonstrate

    summary = build_and_demonstrate(tmp_path / "store")
    assert summary["collection_name"] == COLLECTION_NAME
    assert summary["collection_count"] == 18
    assert summary["embedding_dimension"] == 526
    assert summary["max_policy_text_length"] == 130
    assert summary["max_indexed_string_length"] == 142
    assert summary["chunk_size"] == 300
    assert summary["chunk_count"] == 18
    assert summary["all_documents_single_chunk"] is True
    assert summary["filter_category"] == DEMO_CATEGORY == "refund"
    assert summary["hits"]
    assert all(hit["category"] == "refund" for hit in summary["hits"])
    assert summary["hits"][0]["doc_id"] == "ZPOL-RF-02"
    assert summary["reopened_collection_count"] == 18
    assert summary["reopened_top_doc_id"] == "ZPOL-RF-02"


def test_d2_is_documented_in_report_and_readme() -> None:
    report = REPORT.read_text(encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    assert "## D2" in report
    assert "TF-IDF" in report
    assert "chroma_store" in report
    assert "Part D D2" in readme
    assert "python -m scripts.partD_build_index" in readme
    assert "TF-IDF" in readme
