"""Raw -> Silver -> Gold standardization and transformation pipeline for RADIX."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


def _normalize_col_name(col: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", col.strip().lower()).strip("_")
    return s or "col"


def build_silver_dataframe(
    raw_df: pd.DataFrame,
    rejected_mask: pd.Series,
    experiment_id: str,
    scenario_id: str,
    ingestion_id: str,
    data_origin: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce standardized Silver DataFrame (valid rows) and Rejected DataFrame (isolated rows).

    Never modifies raw_df in place. Preserves complex values losslessly via (h_real, h_imag)
    plus derived polar features (h_magnitude, h_phase_rad, h_power_linear).
    """
    df = raw_df.copy()
    df.columns = [_normalize_col_name(c) for c in df.columns]

    # Traceability columns on every row
    df["_source_row_idx"] = np.arange(len(df), dtype=np.int64)
    df["_ingestion_id"] = ingestion_id
    df["_data_origin"] = data_origin

    if "experiment_id" not in df.columns:
        df["experiment_id"] = experiment_id
    else:
        df["experiment_id"] = df["experiment_id"].fillna(experiment_id).astype(str)

    if "scenario_id" not in df.columns:
        df["scenario_id"] = scenario_id
    else:
        df["scenario_id"] = df["scenario_id"].fillna(scenario_id).astype(str)

    if "sample_id" not in df.columns:
        df["sample_id"] = [f"{experiment_id}_{i}" for i in range(len(df))]

    # Split valid vs rejected strictly by mask aligned to raw_df index
    mask_arr = rejected_mask.to_numpy(dtype=bool)
    silver_df = df.loc[~mask_arr].copy().reset_index(drop=True)
    rejected_df = df.loc[mask_arr].copy().reset_index(drop=True)

    # Standardize numeric & complex types on Silver without losing precision
    if "snr_db" in silver_df.columns:
        silver_df["snr_db"] = pd.to_numeric(silver_df["snr_db"], errors="coerce").astype(np.float64)

    if "h_real" in silver_df.columns and "h_imag" in silver_df.columns:
        r = pd.to_numeric(silver_df["h_real"], errors="coerce").astype(np.float64)
        i = pd.to_numeric(silver_df["h_imag"], errors="coerce").astype(np.float64)
        silver_df["h_real"] = r
        silver_df["h_imag"] = i
        power = r**2 + i**2
        silver_df["h_power_linear"] = power
        silver_df["h_magnitude"] = np.sqrt(power)
        silver_df["h_phase_rad"] = np.arctan2(i, r)
        silver_df["h_power_db"] = 10.0 * np.log10(np.maximum(power, 1e-18))

    if "timestamp_utc" in silver_df.columns:
        silver_df["timestamp_utc"] = (
            pd.to_datetime(silver_df["timestamp_utc"], errors="coerce", utc=True)
            .dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        )
        silver_df = silver_df.sort_values("timestamp_utc", na_position="last").reset_index(drop=True)

    return silver_df, rejected_df


def build_gold_dataframe(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Silver observations into analytical Gold channel-quality summaries."""
    if silver_df.empty:
        return pd.DataFrame()

    group_cols = [c for c in ("experiment_id", "scenario_id", "_data_origin") if c in silver_df.columns]
    if "snr_db" in silver_df.columns and silver_df["snr_db"].notna().any():
        working = silver_df.copy()
        working["snr_db_rounded"] = working["snr_db"].round(2)
        group_cols.append("snr_db_rounded")
    else:
        working = silver_df

    agg_spec: dict[str, Any] = {"sample_count": ("sample_id", "count")}
    if "h_real" in working.columns:
        agg_spec["h_real_mean"] = ("h_real", "mean")
        agg_spec["h_real_std"] = ("h_real", "std")
    if "h_imag" in working.columns:
        agg_spec["h_imag_mean"] = ("h_imag", "mean")
        agg_spec["h_imag_std"] = ("h_imag", "std")
    if "h_magnitude" in working.columns:
        agg_spec["mag_mean"] = ("h_magnitude", "mean")
        agg_spec["mag_std"] = ("h_magnitude", "std")
        agg_spec["mag_min"] = ("h_magnitude", "min")
        agg_spec["mag_max"] = ("h_magnitude", "max")
        agg_spec["mag_p95"] = ("h_magnitude", lambda s: float(np.percentile(s.dropna(), 95)) if s.notna().any() else np.nan)
    if "h_power_linear" in working.columns:
        agg_spec["power_linear_mean"] = ("h_power_linear", "mean")
        agg_spec["power_linear_std"] = ("h_power_linear", "std")
    if "h_power_db" in working.columns:
        agg_spec["power_db_mean"] = ("h_power_db", "mean")
        agg_spec["power_db_std"] = ("h_power_db", "std")
        agg_spec["power_db_p05"] = ("h_power_db", lambda s: float(np.percentile(s.dropna(), 5)) if s.notna().any() else np.nan)
        agg_spec["power_db_p50"] = ("h_power_db", lambda s: float(np.percentile(s.dropna(), 50)) if s.notna().any() else np.nan)
        agg_spec["power_db_p95"] = ("h_power_db", lambda s: float(np.percentile(s.dropna(), 95)) if s.notna().any() else np.nan)

    gold = working.groupby(group_cols, dropna=False, as_index=False).agg(**agg_spec)
    if "snr_db_rounded" in gold.columns:
        gold = gold.rename(columns={"snr_db_rounded": "snr_db"})
    if "power_linear_mean" in gold.columns and "snr_db" in gold.columns:
        # Estimated effective SNR / noise proxy is informative only when simulated SNR metadata exists
        gold["signal_power_db_from_linear"] = 10.0 * np.log10(np.maximum(gold["power_linear_mean"], 1e-18))
    return gold
