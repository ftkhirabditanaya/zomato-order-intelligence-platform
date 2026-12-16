#!/usr/bin/env python
"""Reproduce Part D Task D4: grounded answers + similarity-threshold guardrail."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.grounded_answers import THRESHOLDS, evaluate_thresholds, render_markdown_report
from app.retrieval_index import DEFAULT_CHROMA_DIR, DEFAULT_SOURCE_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--golden", type=Path, default=PROJECT_ROOT / "data" / "golden_set.json")
    parser.add_argument("--oos", type=Path, default=PROJECT_ROOT / "data" / "oos_questions.json")
    parser.add_argument("--prompt", type=Path, default=PROJECT_ROOT / "prompts" / "rag_answer.txt")
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "d4_grounded_answers_report.md")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_thresholds(
        thresholds=THRESHOLDS,
        source_path=args.source,
        golden_path=args.golden,
        oos_path=args.oos,
        prompt_path=args.prompt,
        chroma_dir=args.chroma_dir,
    )
    report = render_markdown_report(result)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")

    payload = {
        "selected_threshold": result["selected_threshold"],
        "best_retriever": result["best_retriever"],
        "generation_backend": result["generation_backend"],
        "rows": [
            {
                "threshold": row.threshold,
                "golden_answered": row.golden_answered,
                "golden_total": row.golden_total,
                "golden_answered_share": row.golden_answered_share,
                "oos_refused": row.oos_refused,
                "oos_total": row.oos_total,
                "oos_refusal_share": row.oos_refusal_share,
                "combined_correct": row.combined_correct,
                "combined_total": row.combined_total,
                "combined_correct_rate": row.combined_correct_rate,
            }
            for row in result["rows"]
        ],
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Report: {args.report}")
    print(f"Selected threshold: {result['selected_threshold']:.2f}")
    print(f"Best retriever: {result['best_retriever']}")
    print(f"Generation backend: {result['generation_backend']}")
    for row in result["rows"]:
        print(
            f"t={row.threshold:.2f} golden={row.golden_answered}/{row.golden_total} "
            f"oos_refused={row.oos_refused}/{row.oos_total} combined={row.combined_correct}/{row.combined_total} "
            f"rate={row.combined_correct_rate:.4f}"
        )


if __name__ == "__main__":
    main()
