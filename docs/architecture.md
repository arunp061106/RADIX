# RADIX Technical Architecture & Data Contracts

## 1. Platform Overview

**RADIX** transforms simulated and external RF/wireless datasets into validated, versioned, reproducible, and AI-ready datasets using:

- **Simulation / Generation (`Module A`)**: NVIDIA Sionna 2.x (PyTorch-native) running on RTX CUDA or CPU fallback.
- **Ingestion (`Module B`)**: Source-independent adapter layer supporting Sionna NPZ, CSV, Parquet, NumPy (`.npy`/`.npz`), JSON, and NVIDIA Aerial (`pyAerial`/`cuPHY`) HDF5 test vectors.
- **Standardization & Layers (`Module C`)**: Immutable **Raw** → lossless **Silver** (`h_real`, `h_imag`, `h_magnitude`, `h_phase_rad`, `h_power_linear`, `h_power_db`) → aggregated **Gold** summaries + isolated **Rejected** quarantine layer.
- **SignalTrust (`Module D`)**: Configurable rule-based validation & statistical drift engine scoring 6 transparent dimensions (Completeness, Validity, Consistency, Uniqueness, Temporal Integrity, Metadata Integrity).
- **Storage & Catalog (`Module E`)**: Apache Parquet (ZSTD) + DuckDB metadata catalog (`data/catalog/radix.duckdb`) behind an abstract `StorageBackend` interface.
- **Lineage & Reproducibility (`Module F`)**: Parent-child lineage edges, SHA-256 content hashes, experiment manifests, software versions, random seeds.
- **Analytics (`Module G`)**: DuckDB SQL queries directly over stored Parquet layers.
- **Export Center (`Module H`)**: Parquet, CSV, NumPy NPZ, and PyTorch `.pt` exports with reproducible train/val/test splits, readiness reports, and audited override gates for blocked datasets.

## 2. Canonical Complex-Valued Representation

Complex channel coefficients and IQ samples are **never** silently cast to real-only magnitudes:
- Original tensor shapes and complex dtypes are stored in dataset metadata and experiment manifests.
- Tabular Parquet Silver layers store lossless `float64` pairs (`h_real`, `h_imag`) alongside derived polar features (`h_magnitude`, `h_phase_rad`, `h_power_linear`, `h_power_db`).
- Export to `.npz` or `.pt` reconstructs native complex arrays (`complex64` / `torch.complex`).

## 3. NVIDIA Aerial / cuPHY HDF5 Adapter

The `aerial_hdf5` adapter parses real NVIDIA Aerial test-vector conventions:
- Supports HDF5 compound dtypes with `('re', 'im')` or `('real', 'imag')` fields, native complex datasets, or trailing-dimension `[..., 2]` real/imag arrays.
- Prefers standard keys (`rx_iq_data`, `X_tf`, `H_est`, `SrsRxData`, `Y_tf`, `iq_data`, `h_freq`) and extracts gNB/UE config scalars (`n_rx`, `n_prb`, `mu`, `cell_id`, `slot`, `num_layers`, `mcs_index`, `n_tb_byte`).
- Explicitly tags ingested data as `aerial_test_vector`.
- Keeps all `pyAerial`/`cuPHY` container dependencies outside the core laptop environment so RADIX runs cleanly on Windows 11 + RTX 4050.
