"""Rebuild Part D Task 2's persistent retrieval index with one command.

Run from the repository root::

    python -m scripts.partD_build_index

The script rebuilds ``chroma_store/`` from ``data/help_center.json``, then
reopens the persisted collection and repeats the metadata-filtered query to
prove persistence.  It writes no report or source file; the Chroma directory is
already ignored by Git.  D3+ retrieval strategies are not implemented here.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from app.retrieval_index import (
    CATEGORY_BY_PREFIX,
    COLLECTION_NAME,
    DEFAULT_CHROMA_DIR,
    DEFAULT_SOURCE_PATH,
    EMBEDDING_DESCRIPTION,
    EMBEDDING_FALLBACK_REASON,
    build_retrieval_index,
    open_retrieval_index,
    query_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PERSIST_DIRECTORY = PROJECT_ROOT / "chroma_store"
DEMO_QUERY = (
    "My order was cancelled before the restaurant accepted it, "
    "when will I get my refund?"
)
DEMO_CATEGORY = "refund"


def build_and_demonstrate(
    persist_directory: str | Path = PERSIST_DIRECTORY,
    *,
    source_path: str | Path = DEFAULT_SOURCE_PATH,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Rebuild, query, close, reopen, and query again; return actual facts."""
    directory = Path(persist_directory)
    index = build_retrieval_index(
        directory,
        source_path=source_path,
        collection_name=collection_name,
    )
    try:
        hits = query_index(
            index,
            DEMO_QUERY,
            n_results=5,
            category=DEMO_CATEGORY,
        )
        summary: dict[str, Any] = {
            "persist_directory": str(index.persist_directory),
            "collection_name": index.collection_name,
            "collection_count": int(index.collection.count()),
            "embedding_backend": "TF-IDF fallback",
            "embedding_description": EMBEDDING_DESCRIPTION,
            "embedding_fallback_reason": EMBEDDING_FALLBACK_REASON,
            "embedding_dimension": index.embedding_dimension,
            "max_policy_text_length": index.measurements.max_policy_text_length,
            "max_indexed_string_length": index.measurements.max_indexed_string_length,
            "chunk_size": index.measurements.chunk_size,
            "chunk_count": index.measurements.chunk_count,
            "all_documents_single_chunk": index.measurements.all_documents_single_chunk,
            "max_chunk_length": index.measurements.max_chunk_length,
            "document_count": index.measurements.document_count,
            "filter_category": DEMO_CATEGORY,
            "filtered_query": DEMO_QUERY,
            "hits": [asdict(hit) for hit in hits],
            "verification": index.verification,
            "category_by_prefix": dict(CATEGORY_BY_PREFIX),
        }
    finally:
        index.close()

    reopened = open_retrieval_index(
        directory,
        source_path=source_path,
        collection_name=collection_name,
    )
    try:
        reopened_hits = query_index(
            reopened,
            DEMO_QUERY,
            n_results=5,
            category=DEMO_CATEGORY,
        )
        summary["reopened_collection_count"] = int(reopened.collection.count())
        summary["reopened_hits"] = [asdict(hit) for hit in reopened_hits]
        summary["reopened_top_doc_id"] = reopened_hits[0].doc_id if reopened_hits else None
        summary["reopened_verification"] = reopened.verification
    finally:
        reopened.close()

    return summary


def render_summary(summary: dict[str, Any]) -> str:
    """Render the required D2 demonstration output without claiming D3."""
    lines = [
        "Part D Task 2 - persistent retrieval index",
        "==========================================",
        f"Persistence directory: {summary['persist_directory']}",
        f"Collection name: {summary['collection_name']}",
        f"Collection count: {summary['collection_count']}",
        f"Embedding backend: {summary['embedding_backend']}",
        f"Embedding description: {summary['embedding_description']}",
        f"Embedding fallback reason: {summary['embedding_fallback_reason']}",
        f"Embedding dimension: {summary['embedding_dimension']}",
        f"Maximum policy-text length: {summary['max_policy_text_length']} characters",
        f"Maximum indexed-string length: {summary['max_indexed_string_length']} characters",
        f"Chunk size: {summary['chunk_size']} characters",
        f"Chunk count: {summary['chunk_count']}",
        f"All documents single chunk: {summary['all_documents_single_chunk']}",
        f"Maximum chunk length: {summary['max_chunk_length']} characters",
        f"Document count: {summary['document_count']}",
        "",
        f"Metadata filter: category = {summary['filter_category']!r}",
        f"Filtered query: {summary['filtered_query']}",
        "Returned documents (Chroma cosine distance; similarity = 1 - distance):",
        "  doc_id        category  distance   similarity  chunk_id",
    ]
    for hit in summary["hits"]:
        lines.append(
            "  {doc_id:<13} {category:<9} {distance:<10.6f} "
            "{similarity:<10.6f}  {chunk_id}".format(
                doc_id=hit["doc_id"],
                category=hit["category"],
                distance=hit["distance"],
                similarity=hit["similarity"],
                chunk_id=hit["chunk_id"],
            )
        )
    lines.extend(
        [
            "",
            "Persistence check (new client, same directory):",
            f"  Reopened collection count: {summary['reopened_collection_count']}",
            f"  Reopened top document: {summary['reopened_top_doc_id']}",
            f"  Reopened verification: count={summary['reopened_verification']['count']}, "
            f"dimension={summary['reopened_verification']['dimension']}",
            "",
            "D2 only: retrieval strategies, RAG, guardrails, and answer evaluation "
            "are not implemented.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    print(render_summary(build_and_demonstrate()))


if __name__ == "__main__":
    main()
