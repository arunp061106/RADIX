"""Evaluate SignalTrust fault detection with labelled controlled corruptions.

Generates a labelled synthetic dataset with known clean and corrupted observations,
runs SignalTrust, and reports true precision, recall, F1, and per-fault detection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from backend.app.schemas.contracts import DataOriginType
from backend.app.validation.signaltrust import evaluate_dataset


def main() -> int:
    rng = np.random.default_rng(2026)
    n_clean = 500
    df = pd.DataFrame(
        {
            "sample_id": [f"eval_{i}" for i in range(n_clean)],
            "experiment_id": ["eval_exp"] * n_clean,
            "scenario_id": ["eval_scenario"] * n_clean,
            "snr_db": rng.choice([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0], size=n_clean),
            "h_real": rng.normal(0.0, 0.707, size=n_clean),
            "h_imag": rng.normal(0.0, 0.707, size=n_clean),
            "timestamp_utc": pd.date_range("2026-12-01T00:00:00Z", periods=n_clean, freq="100ms").strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            ),
        }
    )

    # Track ground-truth corrupted row labels by fault type
    fault_map: dict[int, str] = {}

    def _inject(idx: int, fault: str, col: str, val) -> None:
        df.loc[idx, col] = val
        fault_map[idx] = fault

    for i in range(5):
        _inject(10 + i, "infinite_h_real", "h_real", np.inf)
    for i in range(5):
        _inject(40 + i, "nan_h_imag", "h_imag", np.nan)
    for i in range(5):
        _inject(80 + i, "snr_out_of_range", "snr_db", 120.0)
    for i in range(5):
        _inject(120 + i, "extreme_magnitude", "h_real", 250.0)
    for i in range(5):
        _inject(160 + i, "invalid_timestamp", "timestamp_utc", "INVALID_TS")

    # Append 5 exact duplicate records (labelled corrupted)
    dup_src = df.iloc[[0, 1, 2, 3, 4]].copy()
    start_dup = len(df)
    df = pd.concat([df, dup_src], ignore_index=True)
    for offset in range(5):
        fault_map[start_dup + offset] = "duplicate_record"

    y_true = np.zeros(len(df), dtype=int)
    for idx in fault_map:
        y_true[idx] = 1

    result = evaluate_dataset(
        df=df,
        dataset_id="signaltrust_eval_labelled",
        dataset_version=1,
        data_origin=DataOriginType.EXTERNAL_SYNTHETIC,
        experiment_id="eval_exp",
        contract_name="canonical_channel_observation",
        metadata={"schema_version": "1.0.0", "source_type": "csv"},
    )
    y_pred = result.rejected_mask.to_numpy(dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_fault: dict[str, dict[str, int]] = {}
    for idx, ftype in fault_map.items():
        stat = per_fault.setdefault(ftype, {"injected": 0, "detected": 0})
        stat["injected"] += 1
        if y_pred[idx] == 1:
            stat["detected"] += 1

    report = {
        "evaluation_dataset": "labelled_controlled_corruptions",
        "total_records": int(len(df)),
        "clean_records": int(np.sum(y_true == 0)),
        "injected_corrupted_records": int(np.sum(y_true == 1)),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "per_fault_detection": per_fault,
        "signaltrust_overall_score": result.report.overall_score,
        "critical_count": result.report.critical_count,
        "warning_count": result.report.warning_count,
        "export_eligibility": result.report.export_eligibility.value,
    }

    out_path = ROOT / "reports" / "signaltrust_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved evaluation report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
