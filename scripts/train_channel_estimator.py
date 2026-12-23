"""Downstream ML Impact Experiment (Honest Baselines, Mini-Batches, 5 Seeds).

Evaluates on the exact same held-out test samples and noise realization:
  1. Noisy input baseline (y)
  2. Analytical MMSE shrinkage formula (y * snr / (1 + snr), unit-power Rayleigh assumption)
  3. Uncleaned raw data (contains NaN / outliers)
  4. Simple cleanup baseline (dropna() + basic range filtering)
  5. SignalTrust-cleaned Silver .pt export

Uses mini-batch Adam training with a dedicated validation split separate from
the held-out test set, repeated across 5 random seeds, reporting mean and spread.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from backend.app.core.config import Settings
from backend.app.schemas.contracts import DataOriginType, ExportRequest, SimulationRequest
from backend.app.services.pipeline_service import RadixService


class ComplexChannelDenoiser(nn.Module):
    """Lightweight MLP predicting denoised (h_real, h_imag) from noisy observation + SNR."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _compute_mse_nmse(pred_ri: torch.Tensor, target_ri: torch.Tensor) -> tuple[float, float]:
    mse = float(torch.mean((pred_ri - target_ri) ** 2).item())
    sig_pow = float(torch.mean(target_ri**2).item())
    nmse_db = float(10.0 * np.log10(max(mse / max(sig_pow, 1e-12), 1e-12)))
    return mse, nmse_db


def _make_noisy_pairs(
    h_c: torch.Tensor,
    snr_db: torch.Tensor,
    noise_seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    snr_lin = torch.pow(10.0, torch.clamp(snr_db.cpu(), -20.0, 40.0) / 10.0)
    noise_std = torch.sqrt(1.0 / torch.clamp(snr_lin, min=1e-4) / 2.0)
    nr = torch.randn(h_c.shape, generator=gen, dtype=torch.float32) * noise_std
    ni = torch.randn(h_c.shape, generator=gen, dtype=torch.float32) * noise_std
    x = torch.stack([h_c.real.cpu() + nr, h_c.imag.cpu() + ni, snr_db.cpu() / 20.0], dim=-1)
    y = torch.stack([h_c.real.cpu(), h_c.imag.cpu()], dim=-1)
    return x, y


def _train_single_seed(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    seed: int,
    epochs: int = 40,
    batch_size: int = 256,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = ComplexChannelDenoiser().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    x_val_d, y_val_d = x_val.to(device), y_val.to(device)
    best_val_mse = float("inf")
    best_state = None
    diverged = False

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            opt.step()
        if diverged:
            break

        model.eval()
        with torch.no_grad():
            v_pred = model(x_val_d)
            v_mse = float(loss_fn(v_pred, y_val_d).item())
            if not np.isfinite(v_mse):
                diverged = True
                break
            if v_mse < best_val_mse:
                best_val_mse = v_mse
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if diverged or best_state is None:
        return {
            "seed": seed,
            "diverged_nan": True,
            "val_mse": None,
            "test_mse": None,
            "test_nmse_db": None,
        }

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        t_pred = model(x_test.to(device)).cpu()
    test_mse, test_nmse_db = _compute_mse_nmse(t_pred, y_test)
    return {
        "seed": seed,
        "diverged_nan": False,
        "val_mse": round(best_val_mse, 6),
        "test_mse": round(test_mse, 6),
        "test_nmse_db": round(test_nmse_db, 3),
    }


def _aggregate_seeds(runs: list[dict]) -> dict:
    ok = [r for r in runs if not r["diverged_nan"] and r["test_mse"] is not None]
    n_div = len(runs) - len(ok)
    if not ok:
        return {
            "seeds_run": len(runs),
            "diverged_count": n_div,
            "test_mse_mean": None,
            "test_mse_std": None,
            "test_nmse_db_mean": None,
            "test_nmse_db_std": None,
            "test_nmse_db_min": None,
            "test_nmse_db_max": None,
            "per_seed": runs,
        }
    mses = [r["test_mse"] for r in ok]
    nmses = [r["test_nmse_db"] for r in ok]
    return {
        "seeds_run": len(runs),
        "diverged_count": n_div,
        "test_mse_mean": round(float(np.mean(mses)), 6),
        "test_mse_std": round(float(np.std(mses)), 6),
        "test_nmse_db_mean": round(float(np.mean(nmses)), 3),
        "test_nmse_db_std": round(float(np.std(nmses)), 3),
        "test_nmse_db_min": round(float(np.min(nmses)), 3),
        "test_nmse_db_max": round(float(np.max(nmses)), 3),
        "per_seed": runs,
    }


def main() -> int:
    seeds = [0, 1, 2, 3, 4]
    epochs = 40
    batch_size = 256

    with tempfile.TemporaryDirectory(prefix="radix_ml_impact_") as td:
        tmp = Path(td)
        data_dir = tmp / "data"
        settings = Settings(
            data_dir=str(data_dir),
            config_dir=str(ROOT / "configs"),
            reports_dir=str(ROOT / "reports"),
            duckdb_path=str(data_dir / "catalog" / "radix.duckdb"),
        )
        settings.ensure_directories()
        svc = RadixService(settings=settings)
        try:
            # 1. Held-out clean Sionna test set (seed=777) — never used for training or validation
            test_res = svc.run_simulation_experiment(
                SimulationRequest(
                    scenario_id="3gpp_tdl_ofdm",
                    seed=777,
                    batch_size=4,
                    num_subcarriers=32,
                    num_ofdm_symbols=4,
                    snr_db_values=[0.0, 5.0, 10.0, 15.0],
                    device="auto",
                    auto_run_pipeline=True,
                )
            )
            test_pt = svc.export(
                ExportRequest(
                    dataset_id=test_res["pipeline_result"]["silver_dataset"]["dataset_id"],
                    export_format="pt",
                    split_enabled=False,
                )
            )
            test_bundle = torch.load(svc.storage.resolve(test_pt.export_path), weights_only=False)
            x_test, y_test = _make_noisy_pairs(test_bundle["h_complex"], test_bundle["snr_db"], noise_seed=9999)

            # Analytical baselines evaluated on the exact same x_test and y_test
            noisy_mse, noisy_nmse_db = _compute_mse_nmse(x_test[:, :2], y_test)
            snr_lin_test = torch.pow(10.0, (x_test[:, 2] * 20.0) / 10.0).unsqueeze(-1)
            shrink_pred = x_test[:, :2] * (snr_lin_test / (1.0 + snr_lin_test))
            shrink_mse, shrink_nmse_db = _compute_mse_nmse(shrink_pred, y_test)

            # 2. Training source: Sionna channel + 3% controlled faults
            train_sim = svc.run_simulation_experiment(
                SimulationRequest(
                    scenario_id="3gpp_tdl_ofdm",
                    seed=42,
                    batch_size=6,
                    num_subcarriers=32,
                    num_ofdm_symbols=4,
                    snr_db_values=[0.0, 5.0, 10.0, 15.0],
                    device="auto",
                    auto_run_pipeline=False,
                )
            )
            with np.load(train_sim["manifest"]["raw_file_path"], allow_pickle=False) as npz:
                h_clean = np.asarray(npz["h_freq"]).reshape(-1)
                snr_clean = np.repeat(np.asarray(npz["snr_db"]), h_clean.size // np.asarray(npz["snr_db"]).size)

            n = h_clean.size
            df_dirty = pd.DataFrame(
                {
                    "sample_id": [f"tr_{i}" for i in range(n)],
                    "experiment_id": ["ml_train_exp"] * n,
                    "scenario_id": ["3gpp_tdl_ofdm"] * n,
                    "snr_db": snr_clean.astype(np.float64),
                    "h_real": np.real(h_clean).astype(np.float64),
                    "h_imag": np.imag(h_clean).astype(np.float64),
                }
            )
            rng = np.random.default_rng(123)
            corrupt_idx = rng.choice(n, size=max(10, int(0.03 * n)), replace=False)
            df_dirty.loc[corrupt_idx[: len(corrupt_idx) // 3], "h_real"] = np.nan
            df_dirty.loc[corrupt_idx[len(corrupt_idx) // 3 : 2 * len(corrupt_idx) // 3], "h_imag"] = 350.0
            df_dirty.loc[corrupt_idx[2 * len(corrupt_idx) // 3 :], "snr_db"] = 180.0

            dirty_csv = tmp / "train_raw_uncleaned.csv"
            df_dirty.to_csv(dirty_csv, index=False)

            # Ingest through RADIX -> produces SignalTrust-cleaned Silver
            ing_res = svc.ingest_file(
                dirty_csv,
                source_type="csv",
                dataset_name="ml_train",
                experiment_id="ml_train_exp",
                scenario_id="3gpp_tdl_ofdm",
                data_origin=DataOriginType.SYNTHETIC_SIMULATION,
                allow_duplicate_file=True,
            )

            # Build (A) Uncleaned raw tensors
            raw_h = torch.complex(
                torch.tensor(df_dirty["h_real"].to_numpy(dtype=np.float32)),
                torch.tensor(df_dirty["h_imag"].to_numpy(dtype=np.float32)),
            )
            raw_snr = torch.tensor(df_dirty["snr_db"].to_numpy(dtype=np.float32))
            x_raw, y_raw = _make_noisy_pairs(raw_h, raw_snr, noise_seed=555)

            # Build (B) Simple baseline: dropna() + basic SNR/magnitude range filter
            df_simple = df_dirty.dropna(subset=["h_real", "h_imag", "snr_db"]).copy()
            mag_simple = np.sqrt(df_simple["h_real"] ** 2 + df_simple["h_imag"] ** 2)
            df_simple = df_simple[
                (df_simple["snr_db"] >= -30.0)
                & (df_simple["snr_db"] <= 60.0)
                & (mag_simple <= 100.0)
            ].reset_index(drop=True)
            simp_h = torch.complex(
                torch.tensor(df_simple["h_real"].to_numpy(dtype=np.float32)),
                torch.tensor(df_simple["h_imag"].to_numpy(dtype=np.float32)),
            )
            simp_snr = torch.tensor(df_simple["snr_db"].to_numpy(dtype=np.float32))
            x_simp, y_simp = _make_noisy_pairs(simp_h, simp_snr, noise_seed=555)

            # Build (C) SignalTrust-cleaned Silver .pt export with train/val split (separate from held-out test)
            clean_exp = svc.export(
                ExportRequest(
                    dataset_id=ing_res["silver_dataset"]["dataset_id"],
                    export_format="pt",
                    split_enabled=True,
                    train_ratio=0.8,
                    val_ratio=0.2,
                    test_ratio=0.0,
                    split_seed=42,
                    allow_override=True,
                    override_reason="Training benchmark on cleaned Silver subset after quarantining faults",
                )
            )
            clean_bundle = torch.load(svc.storage.resolve(clean_exp.export_path), weights_only=False)
            x_st_all, y_st_all = _make_noisy_pairs(clean_bundle["h_complex"], clean_bundle["snr_db"], noise_seed=555)

            def _split_tv(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                perm = torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(42))
                n_tr = int(0.8 * x.shape[0])
                return x[perm[:n_tr]], y[perm[:n_tr]], x[perm[n_tr:]], y[perm[n_tr:]]

            raw_tr_x, raw_tr_y, raw_va_x, raw_va_y = _split_tv(x_raw, y_raw)
            simp_tr_x, simp_tr_y, simp_va_x, simp_va_y = _split_tv(x_simp, y_simp)
            st_tr_idx = clean_bundle["splits"]["train"]
            st_va_idx = clean_bundle["splits"]["val"]
            st_tr_x, st_tr_y = x_st_all[st_tr_idx], y_st_all[st_tr_idx]
            st_va_x, st_va_y = x_st_all[st_va_idx], y_st_all[st_va_idx]

            raw_runs = [_train_single_seed(raw_tr_x, raw_tr_y, raw_va_x, raw_va_y, x_test, y_test, s, epochs, batch_size) for s in seeds]
            simp_runs = [_train_single_seed(simp_tr_x, simp_tr_y, simp_va_x, simp_va_y, x_test, y_test, s, epochs, batch_size) for s in seeds]
            st_runs = [_train_single_seed(st_tr_x, st_tr_y, st_va_x, st_va_y, x_test, y_test, s, epochs, batch_size) for s in seeds]

            report = {
                "experiment": "downstream_ml_channel_denoiser",
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "training_config": {"epochs": epochs, "batch_size": batch_size, "seeds": seeds, "train_val_split": "80/20"},
                "held_out_test_samples": int(x_test.shape[0]),
                "injected_fault_rows": int(len(corrupt_idx)),
                "simple_filter_kept_rows": int(len(df_simple)),
                "signaltrust_quarantined_rows": int(ing_res["ingestion"]["rows_rejected"]),
                "baselines_on_same_test_set": {
                    "noisy_input_y": {"test_mse": round(noisy_mse, 6), "test_nmse_db": round(noisy_nmse_db, 3)},
                    "analytical_shrinkage_mmse": {"test_mse": round(shrink_mse, 6), "test_nmse_db": round(shrink_nmse_db, 3)},
                },
                "uncleaned_raw_model": _aggregate_seeds(raw_runs),
                "dropna_range_filter_model": _aggregate_seeds(simp_runs),
                "signaltrust_cleaned_model": _aggregate_seeds(st_runs),
            }

            out_path = ROOT / "reports" / "ml_impact_report.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            print(f"Saved ML impact report to {out_path}")
            return 0
        finally:
            svc.catalog.close()


if __name__ == "__main__":
    raise SystemExit(main())
