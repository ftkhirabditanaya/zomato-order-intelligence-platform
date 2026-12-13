"""D2 persistent retrieval index over the 18 help-centre policy documents.

Embedding backend
-----------------
No sentence-embedding model is cached locally, and this milestone does not
download one.  The brief's permitted dense stand-in is therefore used:
**TF-IDF vectors with cosine similarity** (scikit-learn ``TfidfVectorizer``).
These are explicitly *not* sentence-embedding vectors and no model-based
performance is claimed.

The indexed string for every policy is exactly ``"<doc_id>: <text>"`` so that
policy identifiers are searchable.  Documents are stored in a persistent
ChromaDB collection created with cosine distance; Chroma returns a distance,
so cosine similarity is ``1 - distance``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import chromadb
from chromadb.config import Settings
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_PATH = PROJECT_ROOT / "data" / "help_center.json"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_store"
VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"

COLLECTION_NAME = "zomato_help_center"
EXPECTED_DOCUMENT_COUNT = 18
CHUNK_SIZE = 300
COSINE_SPACE = "cosine"
UNIT_NORM_TOLERANCE = 1e-6

EMBEDDING_BACKEND = "tfidf"
EMBEDDING_DESCRIPTION = (
    "TF-IDF fallback (scikit-learn TfidfVectorizer, word 1-2 grams, "
    "L2-normalised); not a sentence-embedding model"
)
EMBEDDING_FALLBACK_REASON = (
    "No all-MiniLM-L6-v2 or other sentence-embedding model is cached locally; "
    "no model download or paid API is used. TF-IDF cosine vectors are the "
    "brief's permitted dense stand-in."
)

# Policy-ID prefixes are the source of meaningful category metadata.
CATEGORY_BY_PREFIX: dict[str, str] = {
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
KNOWN_CATEGORIES: frozenset[str] = frozenset(CATEGORY_BY_PREFIX.values())

DOC_ID_PATTERN = re.compile(r"^ZPOL-([A-Z]{2})-\d{2,}$")
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class RetrievalIndexError(ValueError):
    """Corpus, chunking, collection, or query invariants failed."""


class InvalidEmbeddingError(RetrievalIndexError):
    """Embeddings are empty, ragged, non-finite, or not unit length."""


class UnknownPolicyCategoryError(RetrievalIndexError):
    """A policy ID does not carry a documented prefix."""


@dataclass(frozen=True)
class PolicyDocument:
    """One help-centre policy loaded from ``help_center.json``."""

    doc_id: str
    text: str
    category: str

    @property
    def indexed_text(self) -> str:
        return build_indexed_string(self.doc_id, self.text)


@dataclass(frozen=True)
class PolicyChunk:
    """One chunk of an indexed policy string, with stable metadata."""

    id: str
    doc_id: str
    category: str
    text: str
    chunk_index: int
    chunk_count: int


@dataclass(frozen=True)
class CorpusMeasurements:
    """Actual measured corpus/chunk facts, never hardcoded in reports."""

    document_count: int
    max_policy_text_length: int
    max_indexed_string_length: int
    chunk_size: int
    chunk_count: int
    all_documents_single_chunk: bool
    max_chunk_length: int


@dataclass(frozen=True)
class QueryHit:
    """One Chroma result with both cosine distance and similarity."""

    chunk_id: str
    doc_id: str
    category: str
    text: str
    distance: float
    similarity: float


@dataclass
class RetrievalIndex:
    """A built/reopened persistent collection plus its source and embedder."""

    persist_directory: Path
    collection_name: str
    client: Any
    collection: Any
    embedder: "TfidfEmbedder"
    documents: tuple[PolicyDocument, ...]
    chunks: tuple[PolicyChunk, ...]
    measurements: CorpusMeasurements
    embedding_dimension: int
    verification: dict[str, Any] = field(default_factory=dict)
    _closed: bool = field(default=False, repr=False)

    def close(self) -> None:
        """Release Chroma's local file handles; safe to call more than once."""
        if not self._closed:
            self.client.close()
            self._closed = True

    def __enter__(self) -> "RetrievalIndex":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def build_indexed_string(doc_id: str, text: str) -> str:
    """Return the exact indexed string ``"<doc_id>: <text>"``."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("policy text must be a non-empty string")
    return f"{doc_id}: {text}"


def category_from_doc_id(doc_id: str) -> str:
    """Derive category metadata from a documented ``ZPOL-XX-nn`` prefix."""
    if not isinstance(doc_id, str):
        raise UnknownPolicyCategoryError("doc_id must be a string")
    match = DOC_ID_PATTERN.fullmatch(doc_id)
    if not match:
        raise UnknownPolicyCategoryError(f"policy ID has an unexpected format: {doc_id!r}")
    prefix = match.group(1)
    try:
        return CATEGORY_BY_PREFIX[prefix]
    except KeyError as exc:
        raise UnknownPolicyCategoryError(
            f"no category mapping for policy prefix {prefix!r}; "
            f"known prefixes={sorted(CATEGORY_BY_PREFIX)}"
        ) from exc


def load_policy_documents(path: str | Path = DEFAULT_SOURCE_PATH) -> list[PolicyDocument]:
    """Load and validate all 18 source policies, preserving source order."""
    source_path = Path(path)
    try:
        raw = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrievalIndexError(f"cannot read policy JSON {source_path}: {exc}") from exc

    if not isinstance(raw, list):
        raise RetrievalIndexError("help_center.json must contain a JSON list")
    if len(raw) != EXPECTED_DOCUMENT_COUNT:
        raise RetrievalIndexError(
            f"expected {EXPECTED_DOCUMENT_COUNT} policy documents; got {len(raw)}"
        )

    documents: list[PolicyDocument] = []
    seen: set[str] = set()
    for position, item in enumerate(raw):
        if not isinstance(item, dict):
            raise RetrievalIndexError(f"policy #{position} is not a JSON object")
        doc_id = item.get("doc_id")
        text = item.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise RetrievalIndexError(f"policy #{position} has a missing/empty doc_id")
        if not isinstance(text, str) or not text.strip():
            raise RetrievalIndexError(f"policy {doc_id!r} has missing/empty text")
        if doc_id in seen:
            raise RetrievalIndexError(f"duplicate policy doc_id: {doc_id!r}")
        seen.add(doc_id)

        indexed = build_indexed_string(doc_id, text)
        if doc_id not in indexed or text not in indexed:
            raise RetrievalIndexError(f"indexed string lost policy content for {doc_id!r}")
        documents.append(
            PolicyDocument(doc_id=doc_id, text=text, category=category_from_doc_id(doc_id))
        )

    if len(documents) != EXPECTED_DOCUMENT_COUNT or len(seen) != EXPECTED_DOCUMENT_COUNT:
        raise RetrievalIndexError("policy document count/ID uniqueness invariant failed")
    return documents


def recursive_character_split(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Small recursive character splitter equivalent (no network/model use).

    Separators are tried in order; the final empty separator performs a hard
    character split so no returned chunk can exceed ``chunk_size``.  For short,
    self-contained policies this returns the input unchanged as one chunk.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(separators, tuple) or any(not isinstance(s, str) for s in separators):
        raise ValueError("separators must be a tuple of strings")
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = [chunk for chunk in _split_recursive(text, chunk_size, separators) if chunk]
    if not chunks:
        raise RetrievalIndexError("recursive splitter produced no chunks")
    if any(len(chunk) > chunk_size for chunk in chunks):
        raise RetrievalIndexError("recursive splitter produced an oversized chunk")
    return chunks


def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator, rest = separators[0], separators[1:]
    if separator == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(separator)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, rest)

    pieces = [part + separator for part in parts[:-1]]
    if parts[-1]:
        pieces.append(parts[-1])

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(piece) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_recursive(piece, chunk_size, rest))
        elif len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def build_policy_chunks(
    documents: list[PolicyDocument] | tuple[PolicyDocument, ...],
    chunk_size: int = CHUNK_SIZE,
) -> list[PolicyChunk]:
    """Split every indexed policy string; short policies stay one chunk."""
    if not documents:
        raise RetrievalIndexError("at least one policy document is required")

    chunks: list[PolicyChunk] = []
    seen_ids: set[str] = set()
    for document in documents:
        pieces = recursive_character_split(document.indexed_text, chunk_size=chunk_size)
        if not pieces:
            raise RetrievalIndexError(f"policy {document.doc_id!r} produced no chunks")
        chunk_count = len(pieces)
        for position, piece in enumerate(pieces):
            chunk_id = (
                document.doc_id if chunk_count == 1 else f"{document.doc_id}::chunk-{position}"
            )
            if chunk_id in seen_ids:
                raise RetrievalIndexError(f"duplicate chunk ID: {chunk_id!r}")
            seen_ids.add(chunk_id)
            chunks.append(
                PolicyChunk(
                    id=chunk_id,
                    doc_id=document.doc_id,
                    category=document.category,
                    text=piece,
                    chunk_index=position,
                    chunk_count=chunk_count,
                )
            )
    return chunks


def measure_corpus(
    documents: list[PolicyDocument] | tuple[PolicyDocument, ...],
    chunks: list[PolicyChunk] | tuple[PolicyChunk, ...],
) -> CorpusMeasurements:
    """Measure actual character lengths and chunk counts from the corpus."""
    if not documents:
        raise RetrievalIndexError("cannot measure an empty corpus")
    if not chunks:
        raise RetrievalIndexError("cannot measure an empty chunk set")

    max_policy_text_length = max(len(document.text) for document in documents)
    max_indexed_string_length = max(len(document.indexed_text) for document in documents)
    counts = Counter(chunk.doc_id for chunk in chunks)
    all_single = all(counts.get(document.doc_id, 0) == 1 for document in documents)
    return CorpusMeasurements(
        document_count=len(documents),
        max_policy_text_length=max_policy_text_length,
        max_indexed_string_length=max_indexed_string_length,
        chunk_size=CHUNK_SIZE,
        chunk_count=len(chunks),
        all_documents_single_chunk=all_single,
        max_chunk_length=max(len(chunk.text) for chunk in chunks),
    )


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)):
        raise InvalidEmbeddingError("embedding norms are not finite")
    zero_rows = np.flatnonzero(norms[:, 0] <= 0.0)
    if zero_rows.size:
        raise InvalidEmbeddingError(
            f"embedding row {int(zero_rows[0])} has zero L2 norm "
            "(no in-vocabulary tokens)"
        )
    return matrix / norms


class TfidfEmbedder:
    """Deterministic TF-IDF embedder used for both documents and queries."""

    description = EMBEDDING_DESCRIPTION

    def __init__(self, vectorizer: TfidfVectorizer) -> None:
        if not hasattr(vectorizer, "vocabulary_"):
            raise ValueError("vectorizer must be fitted before constructing the embedder")
        self.vectorizer = vectorizer
        self.dimension = len(vectorizer.vocabulary_)
        if self.dimension <= 0:
            raise InvalidEmbeddingError("TF-IDF vocabulary is empty")

    @classmethod
    def fit(cls, texts: list[str] | tuple[str, ...]) -> "TfidfEmbedder":
        items = list(texts)
        if not items:
            raise InvalidEmbeddingError("cannot fit an embedder on no documents")
        if any(not isinstance(text, str) or not text.strip() for text in items):
            raise ValueError("every embedding input must be a non-empty string")
        vectorizer = TfidfVectorizer(
            lowercase=True,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True,
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float64,
        )
        vectorizer.fit(items)
        return cls(vectorizer)

    def transform(self, texts: list[str] | tuple[str, ...]) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("pass a sequence of strings, not one string")
        items = list(texts)
        if not items:
            return np.empty((0, self.dimension), dtype=np.float64)
        if any(not isinstance(text, str) or not text.strip() for text in items):
            raise ValueError("every embedding input must be a non-empty string")
        matrix = self.vectorizer.transform(items).toarray().astype(np.float64)
        if matrix.shape[1] != self.dimension:
            raise InvalidEmbeddingError("TF-IDF output dimension changed unexpectedly")
        return _normalise_rows(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("query must be a non-empty string")
        return self.transform([text])[0]

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, destination)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfEmbedder":
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"missing persisted TF-IDF vectorizer: {source}")
        loaded = joblib.load(source)
        if not isinstance(loaded, TfidfVectorizer):
            raise RetrievalIndexError(f"{source} does not contain a TfidfVectorizer")
        return cls(loaded)


def validate_embeddings(
    embeddings: Any,
    *,
    expected_count: int | None = None,
    expected_dimension: int | None = None,
    tolerance: float = UNIT_NORM_TOLERANCE,
) -> int:
    """Validate count, consistent dimension, finiteness, and unit L2 length."""
    try:
        matrix = np.asarray(embeddings, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidEmbeddingError(f"embeddings are not a rectangular numeric matrix: {exc}") from exc

    if matrix.ndim != 2:
        raise InvalidEmbeddingError(f"embeddings must be 2-D; got shape {matrix.shape}")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise InvalidEmbeddingError(f"embeddings must be non-empty; got shape {matrix.shape}")
    if expected_count is not None and matrix.shape[0] != expected_count:
        raise InvalidEmbeddingError(
            f"expected {expected_count} embeddings; got {matrix.shape[0]}"
        )
    if expected_dimension is not None and matrix.shape[1] != expected_dimension:
        raise InvalidEmbeddingError(
            f"expected embedding dimension {expected_dimension}; got {matrix.shape[1]}"
        )
    if not np.all(np.isfinite(matrix)):
        raise InvalidEmbeddingError("embeddings contain NaN or infinite values")

    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, rtol=0.0, atol=tolerance):
        worst = float(np.max(np.abs(norms - 1.0)))
        raise InvalidEmbeddingError(
            f"every embedding must have unit L2 length within {tolerance}; "
            f"largest deviation={worst}"
        )
    return int(matrix.shape[1])


def _persistent_client(path: str | Path) -> Any:
    return chromadb.PersistentClient(
        path=str(path),
        settings=Settings(anonymized_telemetry=False),
    )


def collection_space(collection: Any) -> str | None:
    """Read the configured HNSW space, falling back to collection metadata."""
    configuration = getattr(collection, "configuration", None) or {}
    hnsw = configuration.get("hnsw") if isinstance(configuration, dict) else None
    if isinstance(hnsw, dict) and hnsw.get("space"):
        return str(hnsw["space"])
    metadata = getattr(collection, "metadata", None) or {}
    if isinstance(metadata, dict) and metadata.get("hnsw:space"):
        return str(metadata["hnsw:space"])
    return None


def create_cosine_collection(
    client: Any,
    name: str = COLLECTION_NAME,
    *,
    reset: bool = True,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Create/recreate a collection explicitly configured for cosine distance."""
    existing = {
        item.name if hasattr(item, "name") else str(item)
        for item in client.list_collections()
    }
    if name in existing:
        if not reset:
            return client.get_collection(name)
        client.delete_collection(name)

    collection = client.create_collection(
        name=name,
        configuration={"hnsw": {"space": COSINE_SPACE}},
        metadata=metadata or {},
    )
    if collection_space(collection) != COSINE_SPACE:
        raise RetrievalIndexError(
            f"collection {name!r} is not configured for cosine distance; "
            f"space={collection_space(collection)!r}"
        )
    return collection


def build_retrieval_index(
    persist_directory: str | Path = DEFAULT_CHROMA_DIR,
    *,
    source_path: str | Path = DEFAULT_SOURCE_PATH,
    collection_name: str = COLLECTION_NAME,
    documents: list[PolicyDocument] | tuple[PolicyDocument, ...] | None = None,
    chunks: list[PolicyChunk] | tuple[PolicyChunk, ...] | None = None,
    embedder: TfidfEmbedder | None = None,
) -> RetrievalIndex:
    """Rebuild the persistent Chroma collection from source with no duplicates."""
    docs = tuple(load_policy_documents(source_path) if documents is None else documents)
    if not docs:
        raise RetrievalIndexError("at least one policy document is required")
    policy_chunks = tuple(
        build_policy_chunks(list(docs)) if chunks is None else chunks
    )
    if not policy_chunks:
        raise RetrievalIndexError("at least one policy chunk is required")

    backend = embedder or TfidfEmbedder.fit([chunk.text for chunk in policy_chunks])
    embeddings = backend.transform([chunk.text for chunk in policy_chunks])
    dimension = validate_embeddings(
        embeddings,
        expected_count=len(policy_chunks),
        expected_dimension=backend.dimension,
    )

    directory = Path(persist_directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    client = _persistent_client(directory)
    collection = create_cosine_collection(
        client,
        collection_name,
        reset=True,
        metadata={
            "embedding_backend": EMBEDDING_BACKEND,
            "embedding_description": EMBEDDING_DESCRIPTION,
            "embedding_dimension": dimension,
            "chunk_size": CHUNK_SIZE,
        },
    )
    collection.add(
        ids=[chunk.id for chunk in policy_chunks],
        documents=[chunk.text for chunk in policy_chunks],
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "category": chunk.category,
                "doc_id": chunk.doc_id,
                "chunk_index": chunk.chunk_index,
                "chunk_count": chunk.chunk_count,
            }
            for chunk in policy_chunks
        ],
    )
    if collection.count() != len(policy_chunks):
        raise RetrievalIndexError(
            f"collection count {collection.count()} != chunk count {len(policy_chunks)}"
        )

    backend.save(directory / VECTORIZER_FILENAME)
    index = RetrievalIndex(
        persist_directory=directory,
        collection_name=collection_name,
        client=client,
        collection=collection,
        embedder=backend,
        documents=docs,
        chunks=policy_chunks,
        measurements=measure_corpus(docs, policy_chunks),
        embedding_dimension=dimension,
    )
    index.verification = verify_persisted_index(index)
    return index


def open_retrieval_index(
    persist_directory: str | Path = DEFAULT_CHROMA_DIR,
    *,
    source_path: str | Path = DEFAULT_SOURCE_PATH,
    collection_name: str = COLLECTION_NAME,
    documents: list[PolicyDocument] | tuple[PolicyDocument, ...] | None = None,
    chunks: list[PolicyChunk] | tuple[PolicyChunk, ...] | None = None,
) -> RetrievalIndex:
    """Reopen the persisted collection and its matching TF-IDF vectorizer."""
    directory = Path(persist_directory).resolve()
    docs = tuple(load_policy_documents(source_path) if documents is None else documents)
    policy_chunks = tuple(build_policy_chunks(list(docs)) if chunks is None else chunks)
    embedder = TfidfEmbedder.load(directory / VECTORIZER_FILENAME)

    client = _persistent_client(directory)
    try:
        collection = client.get_collection(collection_name)
        if collection_space(collection) != COSINE_SPACE:
            raise RetrievalIndexError(
                f"persisted collection {collection_name!r} is not cosine; "
                f"space={collection_space(collection)!r}"
            )
        index = RetrievalIndex(
            persist_directory=directory,
            collection_name=collection_name,
            client=client,
            collection=collection,
            embedder=embedder,
            documents=docs,
            chunks=policy_chunks,
            measurements=measure_corpus(docs, policy_chunks),
            embedding_dimension=embedder.dimension,
        )
        index.verification = verify_persisted_index(index)
        return index
    except Exception:
        client.close()
        raise


def verify_persisted_index(index: RetrievalIndex) -> dict[str, Any]:
    """Verify count, IDs, metadata, text, dimension, norms, and vector alignment."""
    count = int(index.collection.count())
    if count != len(index.chunks):
        raise RetrievalIndexError(
            f"collection count {count} != source chunk count {len(index.chunks)}"
        )

    data = index.collection.get(include=["metadatas", "documents", "embeddings"])
    ids = list(data.get("ids") or [])
    metadatas = list(data.get("metadatas") or [])
    documents = list(data.get("documents") or [])
    raw_embeddings = data.get("embeddings")
    if raw_embeddings is None:
        raise RetrievalIndexError("Chroma did not return stored embeddings")
    if not (len(ids) == len(metadatas) == len(documents) == count):
        raise RetrievalIndexError("Chroma returned misaligned ids/metadata/documents")

    chunk_by_id = {chunk.id: chunk for chunk in index.chunks}
    if len(chunk_by_id) != len(index.chunks):
        raise RetrievalIndexError("source chunk IDs are not unique")
    if set(ids) != set(chunk_by_id):
        raise RetrievalIndexError("collection IDs do not match source chunk IDs")

    matrix = np.asarray(raw_embeddings, dtype=np.float64)
    dimension = validate_embeddings(
        matrix,
        expected_count=count,
        expected_dimension=index.embedding_dimension,
    )

    expected = index.embedder.transform([chunk.text for chunk in index.chunks])
    expected_by_id = {
        chunk.id: expected[position] for position, chunk in enumerate(index.chunks)
    }
    for position, chunk_id in enumerate(ids):
        chunk = chunk_by_id[chunk_id]
        metadata = metadatas[position] or {}
        if metadata.get("doc_id") != chunk.doc_id:
            raise RetrievalIndexError(f"doc_id metadata misaligned for {chunk_id!r}")
        if metadata.get("category") != chunk.category:
            raise RetrievalIndexError(f"category metadata misaligned for {chunk_id!r}")
        if documents[position] != chunk.text:
            raise RetrievalIndexError(f"stored text misaligned for {chunk_id!r}")
        if not np.allclose(matrix[position], expected_by_id[chunk_id], rtol=0.0, atol=1e-6):
            raise RetrievalIndexError(f"stored vector misaligned for {chunk_id!r}")

    return {
        "count": count,
        "dimension": dimension,
        "ids": ids,
        "categories": sorted({(meta or {}).get("category") for meta in metadatas}),
    }


def distance_to_similarity(distance: float) -> float:
    """Convert Chroma's cosine distance to cosine similarity (``1 - d``)."""
    value = float(distance)
    if not math.isfinite(value):
        raise ValueError("distance must be finite")
    return 1.0 - value


def cosine_similarity(left: Any, right: Any) -> float:
    """Independent cosine similarity used to check Chroma's cosine distances."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"vectors must have equal shape; {a.shape} != {b.shape}")
    if a.ndim != 1:
        raise ValueError("cosine_similarity expects 1-D vectors")
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm <= 0.0 or b_norm <= 0.0:
        raise ValueError("cosine similarity is undefined for zero vectors")
    return float(np.dot(a, b) / (a_norm * b_norm))


def query_index(
    index: RetrievalIndex,
    query_text: str,
    *,
    n_results: int = 5,
    category: str | None = None,
) -> list[QueryHit]:
    """Query the collection, optionally filtered by category metadata."""
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("query_text must be a non-empty string")
    if not isinstance(n_results, int) or n_results <= 0:
        raise ValueError("n_results must be a positive integer")
    if category is not None and category not in KNOWN_CATEGORIES:
        raise ValueError(
            f"unknown category filter {category!r}; known={sorted(KNOWN_CATEGORIES)}"
        )

    available = int(index.collection.count())
    if available <= 0:
        raise RetrievalIndexError("cannot query an empty collection")
    requested = min(n_results, available)

    query_embedding = index.embedder.embed_query(query_text)
    result = index.collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=requested,
        where={"category": category} if category is not None else None,
        include=["documents", "metadatas", "distances"],
    )

    ids = list((result.get("ids") or [[]])[0])
    documents = list((result.get("documents") or [[]])[0])
    metadatas = list((result.get("metadatas") or [[]])[0])
    distances = list((result.get("distances") or [[]])[0])
    if not (len(ids) == len(documents) == len(metadatas) == len(distances)):
        raise RetrievalIndexError("Chroma query returned misaligned result fields")

    hits: list[QueryHit] = []
    for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        meta = metadata or {}
        hit_category = str(meta.get("category"))
        if category is not None and hit_category != category:
            raise RetrievalIndexError(
                f"metadata filter leaked category {hit_category!r} for {category!r}"
            )
        distance_value = float(distance)
        hits.append(
            QueryHit(
                chunk_id=str(chunk_id),
                doc_id=str(meta.get("doc_id")),
                category=hit_category,
                text=str(text),
                distance=distance_value,
                similarity=distance_to_similarity(distance_value),
            )
        )
    return hits


def sha256_file(path: str | Path) -> str:
    """Return a SHA-256 digest used by tests to prove source immutability."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
