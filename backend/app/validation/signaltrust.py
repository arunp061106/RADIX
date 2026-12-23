"""SignalTrust: Wireless Data Quality & Reliability Engine for RADIX.

Evaluates datasets across 6 transparent, configurable dimensions:
1. Completeness
2. Validity (structural + numeric + NaN/Inf + wireless-specific bounds)
3. Consistency (metadata alignment, complex component integrity, power consistency)
4. Uniqueness (duplicate records & sample identifiers)
5. Temporal integrity (configurable; only enforced when timestamp contract applies)
6. Metadata integrity (origin, manifest fields, schema version, tensor dimensions)

Also performs statistical drift detection (KS test, z-shift, variance ratio, IQR outliers)
when a reference baseline DataFrame is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from backend.app.core.config import Settings, get_validation_config
from backend.app.core.hashing import make_id, utc_now_iso
from backend.app.schemas.contracts import (
    DataOriginType,
    DimensionScore,
    ExportEligibilityStatus,
    Severity,
    SignalTrustReport,
    ValidationIssue,
)


@dataclass
class ValidationExecutionResult:
    report: SignalTrustReport
    rejected_mask: pd.Series
    rejected_reasons: dict[int, list[str]] = field(default_factory=dict)


def _clamp_score(val: float) -> float:
    return round(max(0.0, min(100.0, float(val))), 2)


def _add_reason(reasons: dict[int, list[str]], indices: list[int], reason: str) -> None:
    for idx in indices:
        reasons.setdefault(int(idx), []).append(reason)


def evaluate_dataset(
    df: pd.DataFrame,
    dataset_id: str,
    dataset_version: int,
    data_origin: DataOriginType,
    experiment_id: str | None = None,
    contract_name: str = "canonical_channel_observation",
    metadata: dict[str, Any] | None = None,
    baseline_df: pd.DataFrame | None = None,
    settings: Settings | None = None,
    validation_config: dict[str, Any] | None = None,
) -> ValidationExecutionResult:
    """Run all SignalTrust checks and return a full report + rejected-row mask."""
    cfg = validation_config or get_validation_config(settings)
    weights: dict[str, float] = cfg.get("scoring_weights", {})
    th: dict[str, Any] = cfg.get("thresholds", {})
    contracts: dict[str, Any] = cfg.get("contracts", {})
    export_cfg: dict[str, Any] = cfg.get("export_eligibility", {})
    contract = contracts.get(contract_name, contracts.get("external_tabular_rf", {}))

    meta = metadata or {}
    total_rows = int(len(df))
    issues: list[ValidationIssue] = []
    rejected_mask = pd.Series(False, index=df.index)
    rejected_reasons: dict[int, list[str]] = {}

    if total_rows == 0:
        issues.append(
            ValidationIssue(
                rule_id="STRUCT_EMPTY_DATASET",
                category="structural",
                severity=Severity.CRITICAL,
                message="Dataset contains zero records.",
                affected_count=0,
                affected_ratio=1.0,
                remediation="Verify the source generator or input file contains observations.",
            )
        )

    # Track penalties per dimension (start at 100, deduct transparently)
    penalties = {
        "completeness": 0.0,
        "validity": 0.0,
        "consistency": 0.0,
        "uniqueness": 0.0,
        "temporal_integrity": 0.0,
        "metadata_integrity": 0.0,
    }

    # --- 1. Structural Validation ---
    required_cols: list[str] = contract.get("required_columns", [])
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        penalties["completeness"] += min(60.0, 20.0 * len(missing_cols))
        penalties["validity"] += min(40.0, 15.0 * len(missing_cols))
        issues.append(
            ValidationIssue(
                rule_id="STRUCT_MISSING_COLUMNS",
                category="structural",
                severity=Severity.CRITICAL,
                message=f"Missing required columns for contract '{contract_name}': {missing_cols}",
                affected_count=len(missing_cols),
                affected_ratio=round(len(missing_cols) / max(1, len(required_cols)), 4),
                threshold=required_cols,
                observed_value=list(df.columns),
                remediation="Map source columns to the canonical RADIX schema or select an appropriate contract.",
            )
        )

    tensor_shape = meta.get("tensor_shape")
    if tensor_shape and any(int(d) <= 0 for d in tensor_shape):
        penalties["metadata_integrity"] += 40.0
        issues.append(
            ValidationIssue(
                rule_id="STRUCT_INVALID_TENSOR_SHAPE",
                category="structural",
                severity=Severity.CRITICAL,
                message=f"Invalid non-positive tensor dimension detected: {tensor_shape}",
                observed_value=tensor_shape,
                remediation="Check simulation or adapter array dimensions before ingestion.",
            )
        )

    # --- 2. Value Validation (Nulls, NaN, Inf, Ranges, Complex Pairs) ---
    if total_rows > 0:
        null_counts = df.isna().sum()
        total_cells = max(1, total_rows * len(df.columns))
        total_nulls = int(null_counts.sum())
        null_ratio = total_nulls / total_cells
        if total_nulls > 0:
            max_null_warn = float(th.get("max_null_ratio_warn", 0.01))
            max_null_crit = float(th.get("max_null_ratio_critical", 0.10))
            sev = Severity.CRITICAL if null_ratio >= max_null_crit else (Severity.WARNING if null_ratio >= max_null_warn else Severity.INFO)
            if sev != Severity.INFO:
                penalties["completeness"] += min(50.0, null_ratio * 250.0)
            cols_with_nulls = {k: int(v) for k, v in null_counts.items() if v > 0}
            issues.append(
                ValidationIssue(
                    rule_id="VAL_NULL_VALUES",
                    category="value",
                    severity=sev,
                    message=f"Detected {total_nulls} null cell(s) across {len(cols_with_nulls)} column(s) ({null_ratio:.2%}).",
                    affected_count=total_nulls,
                    affected_ratio=round(null_ratio, 4),
                    threshold={"warn": max_null_warn, "critical": max_null_crit},
                    observed_value=cols_with_nulls,
                    remediation="Inspect missing fields and apply explicit imputation or rejection policies.",
                )
            )

        # NaN / Inf in numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        inf_row_mask = pd.Series(False, index=df.index)
        for col in numeric_cols:
            vals = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
            bad_inf = np.isinf(vals)
            if np.any(bad_inf):
                bad_pos = df.index[bad_inf].tolist()
                inf_row_mask.loc[bad_pos] = True
                _add_reason(rejected_reasons, bad_pos, f"infinite_value:{col}")
                count = int(bad_inf.sum())
                ratio = count / total_rows
                penalties["validity"] += min(35.0, max(10.0, ratio * 200.0))
                issues.append(
                    ValidationIssue(
                        rule_id=f"VAL_INFINITE_{col.upper()}",
                        category="value",
                        severity=Severity.CRITICAL,
                        message=f"Column '{col}' contains {count} infinite value(s).",
                        affected_count=count,
                        affected_ratio=round(ratio, 4),
                        sample_indices=[int(i) for i in bad_pos[:20]],
                        remediation="Isolate corrupted records and inspect upstream numerical overflow/division by zero.",
                    )
                )
        rejected_mask = rejected_mask | inf_row_mask

        # SNR range validation
        if "snr_db" in df.columns:
            snr_num = pd.to_numeric(df["snr_db"], errors="coerce")
            snr_min = float(th.get("snr_db_min", -30.0))
            snr_max = float(th.get("snr_db_max", 60.0))
            non_null_snr = snr_num.notna()
            # Unparseable non-null values
            unparseable = df["snr_db"].notna() & snr_num.isna()
            if unparseable.any():
                bad_pos = df.index[unparseable].tolist()
                rejected_mask.loc[bad_pos] = True
                _add_reason(rejected_reasons, bad_pos, "invalid_numeric:snr_db")
                penalties["validity"] += 20.0
                issues.append(
                    ValidationIssue(
                        rule_id="VAL_SNR_NON_NUMERIC",
                        category="value",
                        severity=Severity.CRITICAL,
                        message=f"Column 'snr_db' has {int(unparseable.sum())} non-numeric value(s).",
                        affected_count=int(unparseable.sum()),
                        affected_ratio=round(float(unparseable.mean()), 4),
                        sample_indices=[int(i) for i in bad_pos[:20]],
                        remediation="Ensure SNR values are numeric floats in dB.",
                    )
                )
            out_of_range = non_null_snr & np.isfinite(snr_num) & ((snr_num < snr_min) | (snr_num > snr_max))
            if out_of_range.any():
                bad_pos = df.index[out_of_range].tolist()
                rejected_mask.loc[bad_pos] = True
                _add_reason(rejected_reasons, bad_pos, "out_of_range:snr_db")
                ratio = float(out_of_range.mean())
                penalties["validity"] += min(30.0, max(10.0, ratio * 150.0))
                issues.append(
                    ValidationIssue(
                        rule_id="VAL_SNR_OUT_OF_RANGE",
                        category="wireless",
                        severity=Severity.CRITICAL,
                        message=f"Detected {int(out_of_range.sum())} SNR value(s) outside configured range [{snr_min}, {snr_max}] dB.",
                        affected_count=int(out_of_range.sum()),
                        affected_ratio=round(ratio, 4),
                        threshold={"min_db": snr_min, "max_db": snr_max},
                        observed_value={
                            "min": round(float(snr_num[non_null_snr & np.isfinite(snr_num)].min()), 3),
                            "max": round(float(snr_num[non_null_snr & np.isfinite(snr_num)].max()), 3),
                        },
                        sample_indices=[int(i) for i in bad_pos[:20]],
                        remediation="Verify SNR unit convention (dB vs linear) or update validation.yaml bounds.",
                    )
                )

        # --- 3. Complex Channel Coefficient Validation (Wireless-Specific) ---
        for pair in contract.get("complex_pairs", []):
            r_col, i_col = pair["real"], pair["imag"]
            if r_col in df.columns and i_col in df.columns:
                r_num = pd.to_numeric(df[r_col], errors="coerce")
                i_num = pd.to_numeric(df[i_col], errors="coerce")
                bad_complex = r_num.isna() | i_num.isna() | ~np.isfinite(r_num) | ~np.isfinite(i_num)
                if bad_complex.any():
                    bad_pos = df.index[bad_complex].tolist()
                    rejected_mask.loc[bad_pos] = True
                    _add_reason(rejected_reasons, bad_pos, f"invalid_complex:{pair['name']}")
                    ratio = float(bad_complex.mean())
                    penalties["validity"] += min(40.0, max(12.0, ratio * 250.0))
                    penalties["consistency"] += min(25.0, max(5.0, ratio * 150.0))
                    issues.append(
                        ValidationIssue(
                            rule_id="WIRELESS_INVALID_COMPLEX_COEFF",
                            category="wireless",
                            severity=Severity.CRITICAL,
                            message=f"Complex pair ({r_col}, {i_col}) has {int(bad_complex.sum())} invalid/NaN/Inf component(s).",
                            affected_count=int(bad_complex.sum()),
                            affected_ratio=round(ratio, 4),
                            sample_indices=[int(i) for i in bad_pos[:20]],
                            remediation="Preserve finite real & imaginary components; quarantine corrupted RF samples.",
                        )
                    )

                valid_complex = ~bad_complex
                if valid_complex.any():
                    mag = np.sqrt(r_num[valid_complex] ** 2 + i_num[valid_complex] ** 2)
                    mag_max = float(th.get("channel_magnitude_max_critical", 100.0))
                    extreme = mag > mag_max
                    if extreme.any():
                        bad_idx = mag.index[extreme].tolist()
                        rejected_mask.loc[bad_idx] = True
                        _add_reason(rejected_reasons, bad_idx, f"extreme_channel_magnitude:{pair['name']}")
                        ratio = float(extreme.sum()) / total_rows
                        penalties["validity"] += min(30.0, max(10.0, ratio * 200.0))
                        issues.append(
                            ValidationIssue(
                                rule_id="WIRELESS_EXTREME_CHANNEL_MAGNITUDE",
                                category="wireless",
                                severity=Severity.CRITICAL,
                                message=f"Detected {int(extreme.sum())} channel sample(s) with magnitude > {mag_max}.",
                                affected_count=int(extreme.sum()),
                                affected_ratio=round(ratio, 4),
                                threshold=mag_max,
                                observed_value=round(float(mag.max()), 4),
                                sample_indices=[int(i) for i in bad_idx[:20]],
                                remediation="Check channel normalization, antenna gain scaling, or corrupted spikes.",
                            )
                        )

                    zero_ratio = float((mag == 0.0).mean())
                    zero_warn = float(th.get("zero_channel_ratio_warn", 0.05))
                    if zero_ratio > zero_warn:
                        penalties["consistency"] += min(25.0, zero_ratio * 80.0)
                        issues.append(
                            ValidationIssue(
                                rule_id="WIRELESS_EXCESSIVE_ZERO_CHANNELS",
                                category="wireless",
                                severity=Severity.WARNING,
                                message=f"{zero_ratio:.2%} of channel coefficients are exact zero (0+0j).",
                                affected_count=int((mag == 0.0).sum()),
                                affected_ratio=round(zero_ratio, 4),
                                threshold=zero_warn,
                                remediation="Confirm whether zero-padding/guard subcarriers are expected or represent dropouts.",
                            )
                        )

                    # Signal power distribution sanity (mean power in dB)
                    power = np.maximum(mag.to_numpy(dtype=np.float64) ** 2, 1e-18)
                    power_db = 10.0 * np.log10(power)
                    p_min_warn = float(th.get("channel_power_db_min_warn", -60.0))
                    p_max_warn = float(th.get("channel_power_db_max_warn", 30.0))
                    mean_pdb = float(np.mean(power_db))
                    if mean_pdb < p_min_warn or mean_pdb > p_max_warn:
                        penalties["consistency"] += 15.0
                        issues.append(
                            ValidationIssue(
                                rule_id="WIRELESS_ABNORMAL_POWER_DISTRIBUTION",
                                category="wireless",
                                severity=Severity.WARNING,
                                message=f"Mean channel power {mean_pdb:.2f} dB outside expected [{p_min_warn}, {p_max_warn}] dB band.",
                                observed_value=round(mean_pdb, 3),
                                threshold={"min_db": p_min_warn, "max_db": p_max_warn},
                                remediation="Verify path-loss normalization settings for this channel model.",
                            )
                        )

                    # Outlier detection via IQR on power
                    q1, q3 = np.percentile(power_db, [25, 75])
                    iqr = max(q3 - q1, 1e-6)
                    iqr_mult = float(th.get("outlier_iqr_multiplier", 3.0))
                    outlier_mask = (power_db < q1 - iqr_mult * iqr) | (power_db > q3 + iqr_mult * iqr)
                    outlier_ratio = float(np.mean(outlier_mask))
                    outlier_warn = float(th.get("outlier_ratio_warn", 0.05))
                    if outlier_ratio > outlier_warn:
                        penalties["consistency"] += min(15.0, outlier_ratio * 100.0)
                        issues.append(
                            ValidationIssue(
                                rule_id="DRIFT_POWER_OUTLIERS",
                                category="drift",
                                severity=Severity.WARNING,
                                message=f"IQR power outlier ratio {outlier_ratio:.2%} exceeds threshold {outlier_warn:.2%}.",
                                affected_count=int(np.sum(outlier_mask)),
                                affected_ratio=round(outlier_ratio, 4),
                                threshold=outlier_warn,
                                observed_value=round(outlier_ratio, 4),
                                remediation="Inspect heavy-tailed fading or injected impulsive interference.",
                            )
                        )

        # --- 4. Integrity Validation (Duplicates & References) ---
        dup_mask = df.duplicated(keep="first")
        dup_count = int(dup_mask.sum())
        if dup_count > 0:
            dup_ratio = dup_count / total_rows
            dup_pos = df.index[dup_mask].tolist()
            rejected_mask.loc[dup_pos] = True
            _add_reason(rejected_reasons, dup_pos, "duplicate_record")
            warn_t = float(th.get("max_duplicate_ratio_warn", 0.01))
            crit_t = float(th.get("max_duplicate_ratio_critical", 0.15))
            sev = Severity.CRITICAL if dup_ratio >= crit_t else Severity.WARNING
            penalties["uniqueness"] += min(60.0, max(8.0, dup_ratio * 250.0))
            issues.append(
                ValidationIssue(
                    rule_id="INT_DUPLICATE_RECORDS",
                    category="integrity",
                    severity=sev,
                    message=f"Detected {dup_count} duplicate record(s) ({dup_ratio:.2%}).",
                    affected_count=dup_count,
                    affected_ratio=round(dup_ratio, 4),
                    threshold={"warn": warn_t, "critical": crit_t},
                    sample_indices=[int(i) for i in dup_pos[:20]],
                    remediation="Deduplicate in Silver layer while preserving rejected copies for audit.",
                )
            )

        if "sample_id" in df.columns:
            dup_ids = df["sample_id"].duplicated(keep="first") & df["sample_id"].notna()
            dup_id_count = int(dup_ids.sum())
            if dup_id_count > 0 and dup_id_count != dup_count:
                dup_id_pos = df.index[dup_ids].tolist()
                rejected_mask.loc[dup_id_pos] = True
                _add_reason(rejected_reasons, dup_id_pos, "duplicate_sample_id")
                penalties["uniqueness"] += min(40.0, max(10.0, (dup_id_count / total_rows) * 200.0))
                issues.append(
                    ValidationIssue(
                        rule_id="INT_DUPLICATE_SAMPLE_ID",
                        category="integrity",
                        severity=Severity.CRITICAL,
                        message=f"Detected {dup_id_count} duplicate sample_id values.",
                        affected_count=dup_id_count,
                        affected_ratio=round(dup_id_count / total_rows, 4),
                        sample_indices=[int(i) for i in dup_id_pos[:20]],
                        remediation="Regenerate deterministic unique sample identifiers.",
                    )
                )

        if "experiment_id" in df.columns and experiment_id:
            mismatch = df["experiment_id"].notna() & (df["experiment_id"].astype(str) != str(experiment_id))
            if mismatch.any():
                penalties["consistency"] += 15.0
                issues.append(
                    ValidationIssue(
                        rule_id="INT_EXPERIMENT_ID_MISMATCH",
                        category="integrity",
                        severity=Severity.WARNING,
                        message=f"{int(mismatch.sum())} row(s) have experiment_id differing from manifest '{experiment_id}'.",
                        affected_count=int(mismatch.sum()),
                        affected_ratio=round(float(mismatch.mean()), 4),
                        remediation="Reconcile experiment_id metadata between records and manifest.",
                    )
                )

        # --- 5. Temporal Validation (only when timestamp column exists) ---
        ts_col = contract.get("optional_timestamp_column", "timestamp_utc")
        if ts_col in df.columns:
            parsed_ts = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
            bad_ts = df[ts_col].notna() & parsed_ts.isna()
            if bad_ts.any():
                bad_pos = df.index[bad_ts].tolist()
                rejected_mask.loc[bad_pos] = True
                _add_reason(rejected_reasons, bad_pos, f"invalid_timestamp:{ts_col}")
                penalties["temporal_integrity"] += min(50.0, max(15.0, float(bad_ts.mean()) * 200.0))
                issues.append(
                    ValidationIssue(
                        rule_id="TEMP_INVALID_TIMESTAMPS",
                        category="temporal",
                        severity=Severity.CRITICAL,
                        message=f"Found {int(bad_ts.sum())} unparseable timestamp value(s) in '{ts_col}'.",
                        affected_count=int(bad_ts.sum()),
                        affected_ratio=round(float(bad_ts.mean()), 4),
                        sample_indices=[int(i) for i in bad_pos[:20]],
                        remediation="Normalize timestamps to ISO-8601 UTC format.",
                    )
                )
            valid_ts = parsed_ts.dropna()
            if len(valid_ts) >= 2:
                if th.get("temporal_require_monotonic", True) and not valid_ts.is_monotonic_increasing:
                    penalties["temporal_integrity"] += 20.0
                    issues.append(
                        ValidationIssue(
                            rule_id="TEMP_OUT_OF_ORDER",
                            category="temporal",
                            severity=Severity.WARNING,
                            message=f"Timestamps in '{ts_col}' are not monotonically increasing.",
                            remediation="Sort observations chronologically in the Silver layer.",
                        )
                    )
                diffs = valid_ts.sort_values().diff().dt.total_seconds().dropna()
                pos_diffs = diffs[diffs > 0]
                if len(pos_diffs) >= 3:
                    median_dt = float(pos_diffs.median())
                    gap_factor = float(th.get("temporal_max_gap_factor", 10.0))
                    big_gaps = pos_diffs[pos_diffs > median_dt * gap_factor]
                    if len(big_gaps) > 0:
                        penalties["temporal_integrity"] += min(25.0, 5.0 * len(big_gaps))
                        issues.append(
                            ValidationIssue(
                                rule_id="TEMP_TIMESTAMP_GAPS",
                                category="temporal",
                                severity=Severity.WARNING,
                                message=f"Detected {len(big_gaps)} timestamp gap(s) exceeding {gap_factor}x median interval ({median_dt:.4f}s).",
                                affected_count=len(big_gaps),
                                observed_value=round(float(big_gaps.max()), 4),
                                threshold=round(median_dt * gap_factor, 4),
                                remediation="Check for dropped packets, stalled capture, or irregular sampling.",
                            )
                        )
        else:
            issues.append(
                ValidationIssue(
                    rule_id="TEMP_NOT_APPLICABLE",
                    category="temporal",
                    severity=Severity.INFO,
                    message=f"No '{ts_col}' column present; temporal ordering checks skipped per contract.",
                )
            )

    # --- 6. Metadata Integrity ---
    missing_meta = [k for k in ("schema_version", "source_type") if not meta.get(k)]
    if missing_meta:
        penalties["metadata_integrity"] += 15.0 * len(missing_meta)
        issues.append(
            ValidationIssue(
                rule_id="META_MISSING_FIELDS",
                category="metadata",
                severity=Severity.WARNING,
                message=f"Dataset metadata is missing recommended fields: {missing_meta}",
                remediation="Ensure ingestion/simulation attaches schema_version and source_type.",
            )
        )
    if meta.get("complex_dtype") and "h_real" in df.columns and "h_imag" not in df.columns:
        penalties["metadata_integrity"] += 40.0
        issues.append(
            ValidationIssue(
                rule_id="META_COMPLEX_DATA_LOSS",
                category="wireless",
                severity=Severity.CRITICAL,
                message="Complex source detected but imaginary component column is missing.",
                remediation="Always preserve complex values via lossless (h_real, h_imag) representation.",
            )
        )

    # --- 7. Statistical Drift Detection vs Baseline ---
    drift_summary: dict[str, Any] = {"compared_to_baseline": False}
    if baseline_df is not None and len(baseline_df) >= 20 and total_rows >= 20:
        drift_summary["compared_to_baseline"] = True
        drift_metrics: dict[str, Any] = {}
        cur_w = df.copy()
        ref_w = baseline_df.copy()
        if {"h_real", "h_imag"}.issubset(cur_w.columns) and "h_magnitude" not in cur_w.columns:
            r_c = pd.to_numeric(cur_w["h_real"], errors="coerce")
            i_c = pd.to_numeric(cur_w["h_imag"], errors="coerce")
            cur_w["h_magnitude"] = np.sqrt(r_c**2 + i_c**2)
            cur_w["h_power_linear"] = r_c**2 + i_c**2
        if {"h_real", "h_imag"}.issubset(ref_w.columns) and "h_magnitude" not in ref_w.columns:
            r_b = pd.to_numeric(ref_w["h_real"], errors="coerce")
            i_b = pd.to_numeric(ref_w["h_imag"], errors="coerce")
            ref_w["h_magnitude"] = np.sqrt(r_b**2 + i_b**2)
            ref_w["h_power_linear"] = r_b**2 + i_b**2

        compare_cols = [c for c in ("h_real", "h_imag", "h_magnitude", "h_power_linear", "snr_db") if c in cur_w.columns and c in ref_w.columns]
        for col in compare_cols:
            cur = pd.to_numeric(cur_w[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
            ref = pd.to_numeric(ref_w[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
            if len(cur) < 10 or len(ref) < 10:
                continue
            ref_std = max(float(np.std(ref)), 1e-9)
            z_shift = abs(float(np.mean(cur)) - float(np.mean(ref))) / ref_std
            var_ratio = float(np.var(cur) + 1e-12) / float(np.var(ref) + 1e-12)
            ks_stat, ks_p = stats.ks_2samp(ref, cur)
            drift_metrics[col] = {
                "ref_mean": round(float(np.mean(ref)), 5),
                "cur_mean": round(float(np.mean(cur)), 5),
                "mean_shift_z": round(z_shift, 4),
                "variance_ratio": round(var_ratio, 4),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 6),
            }
            if z_shift >= float(th.get("drift_mean_shift_z_critical", 4.5)):
                penalties["consistency"] += 15.0
                issues.append(
                    ValidationIssue(
                        rule_id=f"DRIFT_MEAN_SHIFT_{col.upper()}",
                        category="drift",
                        severity=Severity.WARNING,
                        message=f"Significant distribution mean shift on '{col}' (z={z_shift:.2f}).",
                        observed_value=round(z_shift, 3),
                        threshold=float(th.get("drift_mean_shift_z_critical", 4.5)),
                        remediation="Verify whether scenario/SNR changed or unexpected drift occurred.",
                    )
                )
            elif ks_p < float(th.get("drift_ks_pvalue_warn", 0.01)):
                issues.append(
                    ValidationIssue(
                        rule_id=f"DRIFT_KS_TEST_{col.upper()}",
                        category="drift",
                        severity=Severity.INFO,
                        message=f"Two-sample KS test detected distribution difference on '{col}' (D={ks_stat:.3f}, p={ks_p:.4g}).",
                        observed_value=round(float(ks_stat), 4),
                        threshold=float(th.get("drift_ks_pvalue_warn", 0.01)),
                    )
                )
        drift_summary["metrics"] = drift_metrics

    # --- 7b. ML-Based Multivariate Anomaly Detection (IsolationForest) ---
    if bool(th.get("ml_anomaly_enabled", True)) and total_rows >= int(th.get("ml_anomaly_min_rows", 50)):
        ml_cols = [c for c in ("snr_db", "h_real", "h_imag") if c in df.columns]
        if len(ml_cols) >= 2:
            ml_frame = df[ml_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            finite_mask = ml_frame.notna().all(axis=1)
            if int(finite_mask.sum()) >= int(th.get("ml_anomaly_min_rows", 50)):
                try:
                    from sklearn.ensemble import IsolationForest

                    x_mat = ml_frame.loc[finite_mask].to_numpy(dtype=np.float64)
                    contam = float(th.get("ml_anomaly_contamination", 0.03))
                    iso = IsolationForest(n_estimators=100, contamination=contam, random_state=42)
                    preds = iso.fit_predict(x_mat)
                    anom_count = int(np.sum(preds == -1))
                    anom_ratio = anom_count / len(x_mat)
                    drift_summary["ml_isolation_forest"] = {
                        "features": ml_cols,
                        "samples_scored": int(len(x_mat)),
                        "anomalies_flagged": anom_count,
                        "anomaly_ratio": round(anom_ratio, 4),
                        "contamination_param": contam,
                    }
                    if anom_ratio > float(th.get("ml_anomaly_ratio_warn", 0.06)):
                        anom_indices = ml_frame.loc[finite_mask].index[preds == -1].tolist()
                        issues.append(
                            ValidationIssue(
                                rule_id="DRIFT_ML_ISOLATION_FOREST",
                                category="drift",
                                severity=Severity.WARNING,
                                message=(
                                    f"IsolationForest flagged {anom_count} multivariate anomaly candidate(s) "
                                    f"({anom_ratio:.2%}) across {ml_cols}."
                                ),
                                affected_count=anom_count,
                                affected_ratio=round(anom_ratio, 4),
                                threshold=float(th.get("ml_anomaly_ratio_warn", 0.06)),
                                sample_indices=[int(i) for i in anom_indices[:20]],
                                remediation="Inspect flagged multivariate observations for interference spikes or mislabeled scenarios.",
                            )
                        )
                except Exception:
                    pass

    # --- 8. Transparent Dimension Scoring ---
    default_weights = {
        "completeness": 0.22,
        "validity": 0.25,
        "consistency": 0.15,
        "uniqueness": 0.13,
        "temporal_integrity": 0.10,
        "metadata_integrity": 0.15,
    }
    used_weights = {k: float(weights.get(k, v)) for k, v in default_weights.items()}
    w_sum = sum(used_weights.values()) or 1.0
    methods = {
        "completeness": "100 - null/missing-column penalty",
        "validity": "100 - NaN/Inf/range/invalid-complex penalty",
        "consistency": "100 - power-anomaly/zero-channel/drift/mismatch penalty",
        "uniqueness": "100 - duplicate-record & sample_id penalty",
        "temporal_integrity": "100 - unparseable/out-of-order/gap timestamp penalty (100 if N/A)",
        "metadata_integrity": "100 - missing manifest/schema/complex-loss penalty",
    }
    dim_scores: list[DimensionScore] = []
    overall = 0.0
    for dim, w in used_weights.items():
        norm_w = w / w_sum
        s = _clamp_score(100.0 - penalties[dim])
        contrib = round(s * norm_w, 2)
        overall += contrib
        dim_issues = sum(
            1 for iss in issues if iss.severity != Severity.INFO and (
                (dim == "completeness" and "MISSING" in iss.rule_id or "NULL" in iss.rule_id)
                or (dim == "validity" and (iss.rule_id.startswith("VAL_") or "INVALID_COMPLEX" in iss.rule_id or "EXTREME" in iss.rule_id))
                or (dim == "uniqueness" and "DUPLICATE" in iss.rule_id)
                or (dim == "temporal_integrity" and iss.category == "temporal")
                or (dim == "metadata_integrity" and iss.category == "metadata")
                or (dim == "consistency" and iss.category == "drift")
            )
        )
        dim_scores.append(
            DimensionScore(
                dimension=dim,
                score=s,
                weight=round(norm_w, 4),
                weighted_contribution=contrib,
                method=methods[dim],
                issues_count=dim_issues,
            )
        )

    overall_score = _clamp_score(overall)
    critical_count = sum(1 for i in issues if i.severity == Severity.CRITICAL)
    warning_count = sum(1 for i in issues if i.severity == Severity.WARNING)
    info_count = sum(1 for i in issues if i.severity == Severity.INFO)

    rejected_count = int(rejected_mask.sum())
    valid_count = max(0, total_rows - rejected_count)

    block_on_crit = bool(export_cfg.get("block_on_critical_failures", True))
    min_ready = float(export_cfg.get("min_overall_score_ready", 80.0))
    if (block_on_crit and critical_count > 0) or total_rows == 0:
        eligibility = ExportEligibilityStatus.BLOCKED
    elif overall_score >= min_ready and warning_count == 0:
        eligibility = ExportEligibilityStatus.READY
    elif overall_score >= float(export_cfg.get("min_overall_score_warning", 60.0)):
        eligibility = ExportEligibilityStatus.READY_WITH_WARNINGS
    else:
        eligibility = ExportEligibilityStatus.BLOCKED

    recommendations = list(dict.fromkeys([i.remediation for i in issues if i.remediation]))

    report = SignalTrustReport(
        report_id=make_id("st"),
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        experiment_id=experiment_id,
        evaluated_at=utc_now_iso(),
        contract_name=contract_name,
        data_origin=data_origin,
        total_records=total_rows,
        valid_records=valid_count,
        rejected_records=rejected_count,
        overall_score=overall_score,
        scoring_methodology=(
            "Weighted average of 6 transparent rule-based dimensions (each starting at 100 "
            "minus documented penalties). Weights loaded from configs/validation.yaml."
        ),
        dimension_scores=dim_scores,
        issues=issues,
        critical_count=critical_count,
        warning_count=warning_count,
        info_count=info_count,
        passed=(critical_count == 0 and total_rows > 0),
        export_eligibility=eligibility,
        drift_summary=drift_summary,
        recommendations=recommendations,
        config_version=str(cfg.get("schema_version", "1.0.0")),
    )
    return ValidationExecutionResult(
        report=report,
        rejected_mask=rejected_mask,
        rejected_reasons=rejected_reasons,
    )
