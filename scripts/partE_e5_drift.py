"""Part E Task 5 drift detection script.

Run from repository root:
    python scripts/partE_e5_drift.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlops.drift import compute_drift_report, format_report_text  # noqa: E402


def main() -> int:
    report = compute_drift_report()  # uses fixed seed 42 internally
    print(format_report_text(report))
    print("===JSON_REPORT===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
