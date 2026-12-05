"""Executable entry point for Task 3.4A: Priority Predictability & Feature-Signal Audit."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.priority_audit import run_priority_audit

if __name__ == "__main__":
    res = run_priority_audit()
    print(f"Baseline Val Macro F1: {res['baseline_val_macro_f1']:.4f}")
    print(f"Best Audit Val Macro F1: {res['best_new_val_macro_f1']:.4f} ({res['best_experiment_id']}, delta={res['delta_macro_f1']:+.4f})")
    print(f"Consistency: {res['consistency_summary']}")
    print(f"Decision: {res['decision']}")
    print(f"Report: {res['report_path']}")
