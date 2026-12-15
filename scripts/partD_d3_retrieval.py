"""Run Part D Task 3 retrieval-strategy evaluation over the 16 golden questions.

Usage (from repository root):
    python -m scripts.partD_d3_retrieval

Prints the D3 markdown report (rank table + metrics + failure analysis) to stdout.
Does not modify the source corpus, golden set, or the D2 Chroma index.
"""
from __future__ import annotations

from app.retrieval_evaluation import evaluate_retrievers, render_markdown_report


def main() -> None:
    result = evaluate_retrievers()
    print(render_markdown_report(result))


if __name__ == "__main__":
    main()
