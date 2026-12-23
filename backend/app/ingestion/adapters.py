"""Multi-source ingestion adapters for RADIX.

Supports:
1. Sionna-generated NPZ datasets (preserves complex tensors & original shape)
2. CSV files
3. Parquet files
4. NumPy arrays (.npy / .npz) including complex64/complex128
5. JSON record arrays
6. NVIDIA Aerial (pyAerial / cuPHY) HDF5 test vectors (.h5 / .hdf5)
   supporting compound ('re','im') or complex datasets and standard metadata keys.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from backend.app.schemas.contracts import DataOriginType


@dataclass
class IngestedPayload:
    """Standardized intermediate representation returned by every source adapter."""

    dataframe: pd.DataFrame
    source_type: str
    data_origin: DataOriginType
    tensor_shape: list[int] = field(default_factory=list)
    tensor_axis_labels: list[str] = field(default_factory=list)
    complex_dtype: str | None = None
    extracted_metadata: dict[str, Any] = field(default_factory=dict)
    raw_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    contract_name: str = "canonical_channel_observation"


def _flatten_complex_tensor(
    arr: np.ndarray,
    axis_labels: list[str] | None = None,
    snr_values: np.ndarray | None = None,
    experiment_id: str | None = None,
    scenario_id: str | None = None,
    max_rows: int = 200_000,
) -> tuple[pd.DataFrame, list[int], list[str], str]:
    """Losslessly flatten a complex-valued N-D array into tabular rows with real/imag columns."""
    original_shape = list(arr.shape)
    dtype_str = str(arr.dtype)
    if arr.size == 0:
        return pd.DataFrame(), original_shape, axis_labels or [], dtype_str

    labels = axis_labels if axis_labels and len(axis_labels) == arr.ndim else [f"dim_{i}" for i in range(arr.ndim)]

    if not np.iscomplexobj(arr):
        complex_arr = arr.astype(np.complex64)
        dtype_str = f"{arr.dtype}->complex64"
    else:
        complex_arr = arr

    total = complex_arr.size
    if total > max_rows:
        # Preserve original shape in metadata, deterministically slice leading dimension or strided index
        flat_indices = np.linspace(0, total - 1, max_rows, dtype=np.int64)
        coords = np.unravel_index(flat_indices, complex_arr.shape)
        vals = complex_arr.reshape(-1)[flat_indices]
    else:
        flat_indices = np.arange(total, dtype=np.int64)
        coords = np.unravel_index(flat_indices, complex_arr.shape)
        vals = complex_arr.reshape(-1)

    exp_label = experiment_id or "ext_exp"
    data: dict[str, Any] = {
        "sample_id": [f"{exp_label}_{int(i)}" for i in flat_indices],
        "experiment_id": [exp_label] * len(flat_indices),
        "scenario_id": [scenario_id or "external_array"] * len(flat_indices),
    }

    for axis_idx, label in enumerate(labels):
        data[label] = coords[axis_idx].astype(np.int64)

    if snr_values is not None and len(snr_values) > 0:
        snr_arr = np.asarray(snr_values, dtype=np.float64).reshape(-1)
        if snr_arr.shape[0] == complex_arr.shape[0]:
            data["snr_db"] = snr_arr[coords[0]]
        elif snr_arr.shape[0] == len(flat_indices):
            data["snr_db"] = snr_arr
        elif snr_arr.shape[0] == 1:
            data["snr_db"] = np.full(len(flat_indices), float(snr_arr[0]), dtype=np.float64)
        else:
            data["snr_db"] = np.full(len(flat_indices), np.nan, dtype=np.float64)
    else:
        data["snr_db"] = np.full(len(flat_indices), np.nan, dtype=np.float64)

    real_vals = np.real(vals).astype(np.float64)
    imag_vals = np.imag(vals).astype(np.float64)
    data["h_real"] = real_vals
    data["h_imag"] = imag_vals
    data["h_magnitude"] = np.sqrt(real_vals**2 + imag_vals**2)
    data["h_phase_rad"] = np.arctan2(imag_vals, real_vals)
    data["h_power_linear"] = real_vals**2 + imag_vals**2
    return pd.DataFrame(data), original_shape, labels, dtype_str


def load_sionna_npz(
    file_path: Path,
    experiment_id: str | None = None,
    scenario_id: str | None = None,
) -> IngestedPayload:
    with np.load(file_path, allow_pickle=False) as npz:
        keys = list(npz.keys())
        meta_raw = {}
        if "metadata_json" in npz:
            meta_str = str(np.asarray(npz["metadata_json"]).item())
            meta_raw = json.loads(meta_str)

        h_key = "h_freq" if "h_freq" in npz else ("h" if "h" in npz else keys[0])
        h_arr = np.asarray(npz[h_key])
        snr_arr = np.asarray(npz["snr_db"]) if "snr_db" in npz else None
        axis_labels = meta_raw.get("tensor_axis_labels")
        exp_id = experiment_id or meta_raw.get("experiment_id") or file_path.stem
        scen_id = scenario_id or meta_raw.get("scenario_id") or "sionna_unknown"

        df, shape, labels, dtype_str = _flatten_complex_tensor(
            h_arr,
            axis_labels=axis_labels,
            snr_values=snr_arr,
            experiment_id=exp_id,
            scenario_id=scen_id,
        )
        raw_arrays = {h_key: h_arr}
        if snr_arr is not None:
            raw_arrays["snr_db"] = snr_arr

        # If noise power / received signal exist and align, preserve power summary
        if "y_power_db" in npz:
            yp = np.asarray(npz["y_power_db"]).reshape(-1)
            raw_arrays["y_power_db"] = yp
        if "effective_snr_db" in npz:
            es = np.asarray(npz["effective_snr_db"]).reshape(-1)
            raw_arrays["effective_snr_db"] = es

        meta_raw["available_keys"] = keys
        meta_raw["primary_tensor_key"] = h_key
        return IngestedPayload(
            dataframe=df,
            source_type="sionna_npz",
            data_origin=DataOriginType.SYNTHETIC_SIMULATION,
            tensor_shape=shape,
            tensor_axis_labels=labels,
            complex_dtype=dtype_str,
            extracted_metadata=meta_raw,
            raw_arrays=raw_arrays,
            contract_name="canonical_channel_observation",
        )


def load_numpy_file(
    file_path: Path,
    experiment_id: str | None = None,
    scenario_id: str | None = None,
    data_origin: DataOriginType = DataOriginType.EXTERNAL_SYNTHETIC,
) -> IngestedPayload:
    exp_id = experiment_id or file_path.stem
    scen_id = scenario_id or "numpy_import"
    if file_path.suffix.lower() == ".npy":
        arr = np.load(file_path, allow_pickle=False)
        df, shape, labels, dtype_str = _flatten_complex_tensor(
            arr, experiment_id=exp_id, scenario_id=scen_id
        )
        return IngestedPayload(
            dataframe=df,
            source_type="numpy_npy",
            data_origin=data_origin,
            tensor_shape=shape,
            tensor_axis_labels=labels,
            complex_dtype=dtype_str,
            extracted_metadata={"array_dtype": str(arr.dtype), "original_shape": shape},
            raw_arrays={"data": arr},
            contract_name="canonical_channel_observation",
        )

    # .npz generic
    with np.load(file_path, allow_pickle=False) as npz:
        keys = list(npz.keys())
        if "metadata_json" in keys and ("h_freq" in keys or "h" in keys):
            return load_sionna_npz(file_path, experiment_id=experiment_id, scenario_id=scenario_id)

        # Prefer first complex array or named signal key
        primary_key = keys[0]
        for candidate in ("h_freq", "h", "iq", "rx_iq_data", "channel", "samples"):
            if candidate in keys:
                primary_key = candidate
                break
        else:
            for k in keys:
                if np.iscomplexobj(npz[k]):
                    primary_key = k
                    break

        arr = np.asarray(npz[primary_key])
        snr_arr = np.asarray(npz["snr_db"]) if "snr_db" in keys else None
        df, shape, labels, dtype_str = _flatten_complex_tensor(
            arr, snr_values=snr_arr, experiment_id=exp_id, scenario_id=scen_id
        )
        return IngestedPayload(
            dataframe=df,
            source_type="numpy_npz",
            data_origin=data_origin,
            tensor_shape=shape,
            tensor_axis_labels=labels,
            complex_dtype=dtype_str,
            extracted_metadata={"available_keys": keys, "primary_key": primary_key, "original_shape": shape},
            raw_arrays={primary_key: arr},
            contract_name="canonical_channel_observation",
        )


def _decode_aerial_complex_array(raw: np.ndarray) -> np.ndarray:
    """Decode NVIDIA Aerial/cuPHY HDF5 complex representations into NumPy complex arrays."""
    if np.iscomplexobj(raw):
        return raw
    # Compound dtype with ('re', 'im') fields as used by cuPHY / MATLAB test vectors
    if raw.dtype.names:
        names_lower = {n.lower(): n for n in raw.dtype.names}
        if "re" in names_lower and "im" in names_lower:
            re = raw[names_lower["re"]].astype(np.float32)
            im = raw[names_lower["im"]].astype(np.float32)
            return re + 1j * im
        if "real" in names_lower and "imag" in names_lower:
            re = raw[names_lower["real"]].astype(np.float32)
            im = raw[names_lower["imag"]].astype(np.float32)
            return re + 1j * im
    # Trailing axis of size 2 representing [real, imag]
    if raw.ndim >= 2 and raw.shape[-1] == 2:
        return raw[..., 0].astype(np.float32) + 1j * raw[..., 1].astype(np.float32)
    return raw.astype(np.complex64)


def load_aerial_hdf5(
    file_path: Path,
    experiment_id: str | None = None,
    scenario_id: str | None = None,
) -> IngestedPayload:
    """Adapter for NVIDIA Aerial (pyAerial / cuPHY) HDF5 test vectors and SRS/PUSCH IQ files.

    Inspects datasets matching common cuPHY/pyAerial conventions (e.g., rx_iq_data, X_tf,
    H_est, SrsRxData, or any complex/compound re-im dataset) and preserves gNB/UE metadata.
    """
    exp_id = experiment_id or file_path.stem
    scen_id = scenario_id or "aerial_test_vector"

    datasets_info: dict[str, dict[str, Any]] = {}
    attrs_meta: dict[str, Any] = {}
    preferred_keys = ["rx_iq_data", "X_tf", "H_est", "SrsRxData", "Y_tf", "iq_data", "h_freq"]
    chosen_key: str | None = None
    chosen_arr: np.ndarray | None = None
    snr_arr: np.ndarray | None = None

    with h5py.File(file_path, "r") as f:
        for k, v in f.attrs.items():
            attrs_meta[k] = v.tolist() if hasattr(v, "tolist") else str(v)

        def _visit(name: str, obj: Any) -> None:
            nonlocal chosen_key, chosen_arr, snr_arr
            if not isinstance(obj, h5py.Dataset):
                return
            datasets_info[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
            leaf = name.split("/")[-1]
            if leaf.lower() in {"snr_db", "snr", "sinr_db"} and snr_arr is None:
                snr_arr = np.asarray(obj[()])
            if chosen_key is None and leaf in preferred_keys:
                chosen_key = name
                chosen_arr = np.asarray(obj[()])

        f.visititems(_visit)

        # Fallback: first complex or compound ('re','im') dataset
        if chosen_arr is None:
            for name, info in datasets_info.items():
                ds = f[name]
                raw = np.asarray(ds[()])
                if np.iscomplexobj(raw) or (raw.dtype.names and any(n.lower() in {"re", "real"} for n in raw.dtype.names)):
                    chosen_key = name
                    chosen_arr = raw
                    break
        if chosen_arr is None and datasets_info:
            first_key = next(iter(datasets_info))
            chosen_key = first_key
            chosen_arr = np.asarray(f[first_key][()])

        # Extract scalar Aerial gNB / UE config attributes if present
        for cfg_name in ("n_rx", "n_prb", "mu", "cell_id", "slot", "num_layers", "mcs_index", "n_tb_byte"):
            if cfg_name in f:
                val = np.asarray(f[cfg_name][()])
                if val.size == 1:
                    attrs_meta[cfg_name] = float(val.item()) if np.issubdtype(val.dtype, np.floating) else int(val.item())

    if chosen_arr is None:
        raise ValueError(f"No readable datasets found in HDF5 file: {file_path}")

    complex_arr = _decode_aerial_complex_array(chosen_arr)
    axis_labels = None
    if complex_arr.ndim == 3:
        axis_labels = ["rx_ant", "subcarrier_idx", "symbol_idx"]
    elif complex_arr.ndim == 4:
        axis_labels = ["batch_idx", "rx_ant", "subcarrier_idx", "symbol_idx"]

    df, shape, labels, dtype_str = _flatten_complex_tensor(
        complex_arr,
        axis_labels=axis_labels,
        snr_values=snr_arr,
        experiment_id=exp_id,
        scenario_id=scen_id,
    )
    contract = "aerial_iq_observation" if axis_labels and "rx_ant" in axis_labels else "canonical_channel_observation"
    return IngestedPayload(
        dataframe=df,
        source_type="aerial_hdf5",
        data_origin=DataOriginType.AERIAL_TEST_VECTOR,
        tensor_shape=shape,
        tensor_axis_labels=labels,
        complex_dtype=dtype_str,
        extracted_metadata={
            "adapter": "aerial_cuphy_pyaerial_hdf5",
            "selected_dataset": chosen_key,
            "datasets": datasets_info,
            "attributes": attrs_meta,
            "note": "Schema follows NVIDIA Aerial/cuPHY HDF5 test-vector conventions (compound re/im or complex arrays).",
        },
        raw_arrays={chosen_key or "iq_data": complex_arr},
        contract_name=contract,
    )


def _infer_contract(df: pd.DataFrame) -> str:
    cols = {c.lower() for c in df.columns}
    if {"h_real", "h_imag"}.issubset(cols):
        return "canonical_channel_observation"
    return "external_tabular_rf"


def load_csv_file(
    file_path: Path,
    experiment_id: str | None = None,
    scenario_id: str | None = None,
    data_origin: DataOriginType = DataOriginType.EXTERNAL_MEASUREMENT,
) -> IngestedPayload:
    df = pd.read_csv(file_path)
    meta = {"original_columns": list(df.columns), "original_dtypes": {k: str(v) for k, v in df.dtypes.items()}}
    if experiment_id and "experiment_id" not in df.columns:
        df["experiment_id"] = experiment_id
    if scenario_id and "scenario_id" not in df.columns:
        df["scenario_id"] = scenario_id
    return IngestedPayload(
        dataframe=df,
        source_type="csv",
        data_origin=data_origin,
        extracted_metadata=meta,
        contract_name=_infer_contract(df),
    )


def load_parquet_file(
    file_path: Path,
    experiment_id: str | None = None,
    scenario_id: str | None = None,
    data_origin: DataOriginType = DataOriginType.EXTERNAL_MEASUREMENT,
) -> IngestedPayload:
    df = pd.read_parquet(file_path)
    meta = {"original_columns": list(df.columns), "original_dtypes": {k: str(v) for k, v in df.dtypes.items()}}
    if experiment_id and "experiment_id" not in df.columns:
        df["experiment_id"] = experiment_id
    if scenario_id and "scenario_id" not in df.columns:
        df["scenario_id"] = scenario_id
    return IngestedPayload(
        dataframe=df,
        source_type="parquet",
        data_origin=data_origin,
        extracted_metadata=meta,
        contract_name=_infer_contract(df),
    )


def load_json_file(
    file_path: Path,
    experiment_id: str | None = None,
    scenario_id: str | None = None,
    data_origin: DataOriginType = DataOriginType.EXTERNAL_MEASUREMENT,
) -> IngestedPayload:
    with file_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        df = pd.DataFrame(raw)
    elif isinstance(raw, dict) and isinstance(raw.get("records"), list):
        df = pd.DataFrame(raw["records"])
    elif isinstance(raw, dict):
        df = pd.DataFrame([raw])
    else:
        raise ValueError("JSON file must contain an array of records or an object with a 'records' list.")
    if experiment_id and "experiment_id" not in df.columns:
        df["experiment_id"] = experiment_id
    if scenario_id and "scenario_id" not in df.columns:
        df["scenario_id"] = scenario_id
    return IngestedPayload(
        dataframe=df,
        source_type="json",
        data_origin=data_origin,
        extracted_metadata={"original_columns": list(df.columns)},
        contract_name=_infer_contract(df),
    )


def load_dataset_by_source(
    file_path: Path,
    source_type: str = "auto",
    experiment_id: str | None = None,
    scenario_id: str | None = None,
    data_origin: DataOriginType | None = None,
) -> IngestedPayload:
    """Dispatch file loading to the matching adapter."""
    ext = file_path.suffix.lower()
    st = source_type.lower()
    if st == "sionna_npz" or (st == "auto" and ext == ".npz" and "sionna" in file_path.name.lower()):
        return load_sionna_npz(file_path, experiment_id=experiment_id, scenario_id=scenario_id)
    if st == "aerial_hdf5" or (st == "auto" and ext in {".h5", ".hdf5"}):
        return load_aerial_hdf5(file_path, experiment_id=experiment_id, scenario_id=scenario_id)
    if st in {"numpy", "numpy_npy", "numpy_npz"} or (st == "auto" and ext in {".npy", ".npz"}):
        return load_numpy_file(
            file_path,
            experiment_id=experiment_id,
            scenario_id=scenario_id,
            data_origin=data_origin or DataOriginType.EXTERNAL_SYNTHETIC,
        )
    if st == "csv" or (st == "auto" and ext == ".csv"):
        return load_csv_file(
            file_path,
            experiment_id=experiment_id,
            scenario_id=scenario_id,
            data_origin=data_origin or DataOriginType.EXTERNAL_MEASUREMENT,
        )
    if st == "parquet" or (st == "auto" and ext == ".parquet"):
        return load_parquet_file(
            file_path,
            experiment_id=experiment_id,
            scenario_id=scenario_id,
            data_origin=data_origin or DataOriginType.EXTERNAL_MEASUREMENT,
        )
    if st == "json" or (st == "auto" and ext == ".json"):
        return load_json_file(
            file_path,
            experiment_id=experiment_id,
            scenario_id=scenario_id,
            data_origin=data_origin or DataOriginType.EXTERNAL_MEASUREMENT,
        )
    raise ValueError(f"Unsupported source_type='{source_type}' for file extension '{ext}'.")
