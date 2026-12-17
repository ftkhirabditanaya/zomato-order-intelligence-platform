#!/usr/bin/env python
"""Reproduce Part D Task D6: judge, component analysis, and author grading."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.assistant_evaluation import (  # noqa: E402
    DEFAULT_D4_SUMMARY_PATH,
    DEFAULT_GOLDEN_PATH,
    DEFAULT_HUMAN_SCORES_PATH,
    DEFAULT_PROMPT_PATH,
    DEFAULT_RUBRIC_PATH,
    DEFAULT_SUPPORT_REPORT_PATH,
    DEFAULT_WORKSHEET_PATH,
    DIMENSIONS,
    EvaluationError,
    apply_human_scores,
    build_summary,
    evaluate_assistant,
    render_markdown_report,
    render_worksheet,
    upsert_support_report,
)
from app.retrieval_index import DEFAULT_CHROMA_DIR, DEFAULT_SOURCE_PATH  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC_PATH)
    parser.add_argument("--d4-summary", type=Path, default=DEFAULT_D4_SUMMARY_PATH)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "d6_assistant_evaluation.md")
    parser.add_argument("--json-out", type=Path, default=PROJECT_ROOT / "reports" / "d6_assistant_evaluation_summary.json")
    parser.add_argument("--worksheet", type=Path, default=DEFAULT_WORKSHEET_PATH)
    parser.add_argument("--support-report", type=Path, default=DEFAULT_SUPPORT_REPORT_PATH)
    parser.add_argument(
        "--human-scores",
        type=Path,
        default=None,
        help="JSON map of Question ID to genuine author accuracy score (1-5); overrides the saved author input.",
    )
    parser.add_argument(
        "--no-human-scores",
        action="store_true",
        help="Regenerate the draft reports without author scores, even if the saved input exists.",
    )
    return parser.parse_args()


def _read_human_scores(path: Path) -> dict[str, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise EvaluationError("human scores file must be a JSON object")
    return payload


def main() -> None:
    args = parse_args()
    try:
        result = evaluate_assistant(
            source_path=args.source,
            golden_path=args.golden,
            prompt_path=args.prompt,
            rubric_path=args.rubric,
            d4_summary_path=args.d4_summary,
            chroma_dir=args.chroma_dir,
            worksheet_path=args.worksheet,
        )
        scores_path = args.human_scores
        if scores_path is None and not args.no_human_scores and DEFAULT_HUMAN_SCORES_PATH.exists():
            scores_path = DEFAULT_HUMAN_SCORES_PATH
        if scores_path:
            result = apply_human_scores(result, _read_human_scores(scores_path))
    except (EvaluationError, OSError, json.JSONDecodeError) as exc:
        print(f"D6 evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    report = render_markdown_report(result)
    worksheet = render_worksheet(result)
    summary = build_summary(result)

    for path, text in (
        (args.report, report),
        (args.worksheet, worksheet),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    upsert_support_report(result, args.support_report)

    answered = sum(1 for row in result.rows if row.threshold_outcome == "Answered")
    refused = sum(1 for row in result.rows if row.threshold_outcome == "Refused")
    hits = sum(1 for row in result.rows if row.hit_at_3)
    print(f"Report: {args.report}")
    print(f"Summary: {args.json_out}")
    print(f"Worksheet: {args.worksheet}")
    print(f"Support section: {args.support_report}")
    print(f"Status: {result.status}")
    print(f"Golden questions: {len(result.rows)}; answered: {answered}; refused: {refused}; D3 Hit@3: {hits}/16")
    print(f"Selected sample: {len(result.selected_ids)} ({', '.join(result.selected_ids)})")
    print(f"Judge backend: {result.judge_backend}; D4 threshold: {result.threshold:.2f}")
    for dimension in DIMENSIONS:
        print(f"mean_{dimension}: {result.means[dimension]:.6f}")
    if result.status == "complete":
        print(f"MAE: {result.mae:.6f}; within_one_share: {result.within_one_share:.6f}")
    else:
        print("Warning: judge is a deterministic lexical-overlap stub; scores are proxies, not authoritative semantic judgments.")
        print("Warning: genuine author accuracy scores are still required; MAE and within-one share are not computed.")
        print(f"Warning: D6 is not complete; fill {args.worksheet} and rerun with --human-scores.")
    print("Warnings: no malformed/out-of-range judge output was accepted; D1-D5 files unchanged; Part E not started.")


if __name__ == "__main__":
    main()
