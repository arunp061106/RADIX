# NVIDIA 6G Developer Program & Aerial Integration Guide

RADIX keeps heavyweight, Linux-only, and enterprise-GPU NVIDIA stacks cleanly decoupled behind standardized ingestion adapters.

## 1. Local Environment vs Remote 6G Ecosystem

| Tool / Framework | Where It Runs | Role in RADIX |
|---|---|---|
| **NVIDIA Sionna `2.2.1`** (PyTorch) | Local Windows 11 + RTX 4050 (`cuda:0`) | Primary simulation & channel generation engine (`Module A`) |
| **PyTorch CUDA (`2.11.0+cu128`)** | Local Windows 11 + RTX 4050 | GPU acceleration & CPU vs GPU benchmarking |
| **NVIDIA Aerial CUDA-Accelerated RAN** (`pyAerial` / `cuPHY`) | Remote Linux + Docker + NVIDIA Container Toolkit (Ampere/Hopper/Grace Hopper) | Exported HDF5 test vectors ingested via `aerial_hdf5` adapter |
| **Aerial Omniverse Digital Twin (AODT)** | Remote workstation/server (Backend: 48 GB+ VRAM, 128–256 GB RAM, 1–2 TB NVMe) | Future ray-tracing / digital twin ingestion source |
| **Sionna Research Kit / Live RAN** | Jetson AGX Orin / DGX Spark + USRP SDR | Future real-RF over-the-air ingestion source |

## 2. Why `aerial-cuda-accelerated-ran` Is Not Run Directly on This Laptop

- Requires bare-metal Linux + Docker + NVIDIA Container Toolkit.
- NGC image (`nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:26-2-cubb`), build artifacts, and Git LFS test vectors exceed laptop disk headroom (~26 GB free).
- `pyAerial` container bundles legacy TensorFlow-based Sionna `0.19.x`, whereas RADIX runs modern PyTorch-native **Sionna `2.2.1`**.

## 3. Using the RADIX Aerial HDF5 Adapter

Inspect any real `pyAerial`/`cuPHY` test vector file:

```powershell
.\.venv\Scripts\python.exe scripts\inspect_aerial_schemas.py path\to\TVnr_XXXX_gNB.h5
```

Then ingest it via the UI (**Data Ingestion → NVIDIA Aerial / cuPHY HDF5**) or API (`POST /api/v1/ingestion/upload` with `source_type=aerial_hdf5`).

Supported complex representations:
- Native HDF5 complex arrays (`complex64` / `complex128`)
- Compound dtypes with `('re', 'im')` or `('real', 'imag')` fields (cuPHY/MATLAB TV convention)
- Trailing-axis `[..., 2]` real/imaginary arrays

Extracted gNB/UE metadata keys: `n_rx`, `n_prb`, `mu`, `cell_id`, `slot`, `num_layers`, `mcs_index`, `n_tb_byte`.
