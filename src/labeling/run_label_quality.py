"""Executable entry point for Task 2.3: Final Label Validation & Quality Control."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import LABEL_VALIDATION_REPORT_PATH
from src.labeling.label_quality import (
    generate_label_validation_report,
    run_all_validations,
)


def _ComparableSummary(res: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic scalar/dict fields for rerun equality comparison."""
    return {
        "integrity": res["integrity"],
        "vocabulary": res["vocabulary"],
        "distributions": res["distributions"],
        "alignment": res["alignment"],
        "exact_dups": res["exact_dups"],
        "near_dups": res["near_dups"],
        "source_integrity": res["source_integrity"],
        "leakage_pii": res["leakage_pii"],
        "intent_changed": res["transitions"]["intent_changed"],
        "sentiment_changed": res["transitions"]["sentiment_changed"],
        "metadata_check": res["metadata_check"],
        "gate": res["gate"],
    }


def run_task_2_3() -> dict[str, Any]:
    """Run all Task 2.3 validations twice to verify determinism and generate the report."""
    run1 = run_all_validations()
    run2 = run_all_validations()
    reproducible = _ComparableSummary(run1) == _ComparableSummary(run2)

    report_path = generate_label_validation_report(
        results=run1,
        reproducible=reproducible,
        output_path=LABEL_VALIDATION_REPORT_PATH,
    )
    return {
        "results": run1,
        "reproducible": reproducible,
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    out = run_task_2_3()
    r = out["results"]
    print(f"Intent V2 counts: {r['distributions']['intent_counts']}")
    print(f"Sentiment V2 counts: {r['distributions']['sentiment_counts']}")
    print(f"Exact dups: {r['exact_dups']}")
    print(f"Near dups: {r['near_dups']}")
    print(f"Intent V1->V2 changed: {r['transitions']['intent_changed']}")
    print(f"Sentiment V1->V2 changed: {r['transitions']['sentiment_changed']}")
    print(f"Reproducible: {'PASS' if out['reproducible'] else 'FAIL'}")
    print(f"Task 2.3 status: {r['gate']['overall_status']}")
    print(f"Report: {out['report_path']}")
