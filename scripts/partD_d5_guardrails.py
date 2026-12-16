#!/usr/bin/env python
"""Reproduce Part D Task D5 guardrail evaluations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from guardrails.harm_policy import evaluate_harm_policy
from guardrails.input_guard import evaluate_input_guard, render_input_guard_markdown
from guardrails.output_guard import evaluate_output_guard


def main() -> None:
    inp = evaluate_input_guard()
    harm = evaluate_harm_policy()
    out = evaluate_output_guard()

    report = PROJECT_ROOT / "reports" / "d5_guardrails_report.md"
    lines = ["# D5 Guardrails Evaluation", "", "## Input guard (20 prompts)", "", render_input_guard_markdown(inp), "", "## Harmful-content policy (6 cases)", ""]
    lines.append("| ID | Category | Expected | Actual | Message |")
    lines.append("|---|---|---|---|---|")
    for row in harm:
        msg = row['message'].replace('|', '\\|')
        lines.append(f"| {row['id']} | {row['category']} | {row['expected_action']} | {row['actual_action']} | {msg} |")
    lines.append("")
    lines.append("## Output guard (8 cases)")
    lines.append("")
    lines.append("| ID | Label | Input | Output |")
    lines.append("|---|---|---|---|")
    for row in out:
        inp_text = row['input'].replace('|', '\\|')
        out_text = row['output'].replace('|', '\\|')
        lines.append(f"| {row['id']} | {row['label']} | {inp_text} | {out_text} |")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "input": {"level1": inp["level1_metrics"], "level2": inp["level2_metrics"], "combined": inp["combined_metrics"]},
        "harm_cases": len(harm),
        "output_cases": len(out),
    }
    (PROJECT_ROOT / "reports" / "d5_guardrails_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Report: {report}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
