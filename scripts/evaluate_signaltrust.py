"""Evaluate SignalTrust fault detection on both:
  1. rule_check: Controlled obvious faults matching explicit rules
  2. subtle_fault_evaluation: Harder subtle faults (small gain offset, swapped I/Q,
     slow drift, near-duplicates) without tuning rules to those injected values.

Reports true precision, recall, F1, false positives, and per-fault detection.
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


def _base_clean_df(n: int = 500, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "sample_id": [f"eval_{i}" for i in range(n)],
            "experiment_id": ["eval_exp"] * n,
            "scenario_id": ["eval_scenario"] * n,
            "snr_db": rng.choice([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0], size=n),
            "h_real": rng.normal(0.0, 0.707, size=n),
            "h_imag": rng.normal(0.0, 0.707, size=n),
            "timestamp_utc": pd.date_range("2026-12-01T00:00:00Z", periods=n, freq="100ms").strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            ),
        }
    )


def _score_eval(name: str, df: pd.DataFrame, fault_map: dict[int, str], baseline_df: pd.DataFrame | None = None) -> dict:
    y_true = np.zeros(len(df), dtype=int)
    for idx in fault_map:
        y_true[idx] = 1

    result = evaluate_dataset(
        df=df,
        dataset_id=f"signaltrust_{name}",
        dataset_version=1,
        data_origin=DataOriginType.EXTERNAL_SYNTHETIC,
        experiment_id="eval_exp",
        contract_name="canonical_channel_observation",
        metadata={"schema_version": "1.0.0", "source_type": "csv"},
        baseline_df=baseline_df,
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
        stat = per_fault.setdefault(ftype, {"injected": 0, "detected_row_quarantine": 0})
        stat["injected"] += 1
        if y_pred[idx] == 1:
            stat["detected_row_quarantine"] += 1

    return {
        "evaluation_suite": name,
        "total_records": int(len(df)),
        "clean_records": int(np.sum(y_true == 0)),
        "injected_corrupted_records": int(np.sum(y_true == 1)),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positives": fp,
        "per_fault_detection": per_fault,
        "dataset_level_issues_triggered": [
            {"rule_id": i.rule_id, "severity": i.severity.value, "affected_count": i.affected_count}
            for i in result.report.issues
            if i.severity.value != "info"
        ],
        "signaltrust_overall_score": result.report.overall_score,
        "critical_count": result.report.critical_count,
        "warning_count": result.report.warning_count,
        "export_eligibility": result.report.export_eligibility.value,
    }


def run_rule_check() -> dict:
    df = _base_clean_df(500, seed=2026)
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

    dup_src = df.iloc[[0, 1, 2, 3, 4]].copy()
    start_dup = len(df)
    df = pd.concat([df, dup_src], ignore_index=True)
    for offset in range(5):
        fault_map[start_dup + offset] = "duplicate_record"

    return _score_eval("rule_check", df, fault_map)


def run_subtle_fault_eval() -> dict:
    baseline_df = _base_clean_df(500, seed=100)
    df = _base_clean_df(500, seed=2027)
    fault_map: dict[int, str] = {}

    # 1. Small gain offset (+60% amplitude scaling on 15 rows)
    for idx in range(30, 45):
        df.loc[idx, "h_real"] = df.loc[idx, "h_real"] * 1.6
        df.loc[idx, "h_imag"] = df.loc[idx, "h_imag"] * 1.6
        fault_map[idx] = "small_gain_offset_1.6x"

    # 2. Swapped I/Q components on 15 rows
    for idx in range(100, 115):
        r_val = float(df.loc[idx, "h_real"])
        i_val = float(df.loc[idx, "h_imag"])
        df.loc[idx, "h_real"] = i_val
        df.loc[idx, "h_imag"] = r_val
        fault_map[idx] = "swapped_iq"

    # 3. Slow linear drift ramp across 40 rows
    for k, idx in enumerate(range(220, 260)):
        df.loc[idx, "h_real"] = float(df.loc[idx, "h_real"]) + 0.06 * k
        fault_map[idx] = "slow_linear_drift"

    # 4. Near-duplicates (copy 10 rows with tiny 1e-5 jitter and new sample_id)
    near_dups = df.iloc[0:10].copy().reset_index(drop=True)
    near_dups["h_real"] = near_dups["h_real"] + 1e-5
    near_dups["h_imag"] = near_dups["h_imag"] - 1e-5
    near_dups["sample_id"] = [f"eval_neardup_{i}" for i in range(10)]
    start_nd = len(df)
    df = pd.concat([df, near_dups], ignore_index=True)
    for offset in range(10):
        fault_map[start_nd + offset] = "near_duplicate_1e-5"

    return _score_eval("subtle_fault_evaluation", df, fault_map, baseline_df=baseline_df)


def main() -> int:
    report = {
        "rule_check": run_rule_check(),
        "subtle_fault_evaluation": run_subtle_fault_eval(),
    }
    out_path = ROOT / "reports" / "signaltrust_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved evaluation report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
