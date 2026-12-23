"""NVIDIA Sionna 2.2+ (PyTorch) wireless channel dataset generator for RADIX.

Always tags generated data explicitly as DataOriginType.SYNTHETIC_SIMULATION.
Preserves exact complex tensor shapes and records full experiment manifests.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.core.config import Settings, get_settings, get_simulation_config
from backend.app.core.hashing import make_id, sha256_file, utc_now_iso
from backend.app.schemas.contracts import (
    DataOriginType,
    ExperimentManifest,
    SimulationRequest,
)


def _select_device(preferred: str) -> str:
    import sionna.phy as sn_phy
    import torch

    available = list(sn_phy.config.available_devices)
    cuda_dev = next((d for d in available if d.startswith("cuda")), None)
    if preferred == "cuda":
        if not torch.cuda.is_available() or cuda_dev is None:
            raise RuntimeError(f"CUDA requested but not available (sionna devices={available}).")
        return cuda_dev
    if preferred == "cpu":
        return "cpu"
    return cuda_dev if (torch.cuda.is_available() and cuda_dev is not None) else "cpu"


def _software_versions(device_used: str) -> dict[str, str]:
    import duckdb
    import pandas as pd
    import pyarrow as pa
    import sionna
    import torch

    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sionna": getattr(sionna, "__version__", "unknown"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "duckdb": duckdb.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "device_used": device_used,
    }
    if torch.cuda.is_available():
        versions["gpu_name"] = torch.cuda.get_device_name(0)
    return versions


def _set_reproducible_seed(seed: int) -> None:
    import sionna.phy as sn_phy
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sn_phy.config.seed = seed


def generate_sionna_dataset(
    request: SimulationRequest,
    output_dir: Path,
    settings: Settings | None = None,
) -> tuple[Path, ExperimentManifest]:
    """Generate a reproducible complex-valued Sionna wireless channel dataset + manifest."""
    import sionna.phy as sn_phy
    import torch
    from sionna.phy.channel import AWGN, cir_to_ofdm_channel, subcarrier_frequencies
    from sionna.phy.channel.tr38901 import AntennaArray, CDL, TDL
    from sionna.phy.ofdm import ResourceGrid

    cfg_root = settings or get_settings()
    sim_cfg = get_simulation_config(cfg_root)
    scenarios = sim_cfg.get("scenarios", {})
    if request.scenario_id not in scenarios:
        raise ValueError(
            f"Unknown scenario '{request.scenario_id}'. Available: {sorted(scenarios.keys())}"
        )
    sc = dict(scenarios[request.scenario_id])

    device_used = _select_device(request.device)
    hw_cfg = sim_cfg.get("hardware", {})
    max_batch = int(hw_cfg.get("max_batch_size", cfg_root.max_gpu_batch_size))

    batch_size = int(request.batch_size or sc.get("batch_size", 8))
    if batch_size > max_batch:
        raise ValueError(f"Requested batch_size={batch_size} exceeds hardware max_batch_size={max_batch}.")

    num_subcarriers = int(request.num_subcarriers or sc.get("num_subcarriers", 64))
    num_ofdm_symbols = int(request.num_ofdm_symbols or sc.get("num_ofdm_symbols", 14))
    carrier_freq = float(request.carrier_frequency_hz or sc.get("carrier_frequency_hz", 3.5e9))
    scs = float(sc.get("subcarrier_spacing_hz", 30_000.0))
    delay_spread = float(request.delay_spread_s or sc.get("delay_spread_s", 100e-9))
    min_speed = float(sc.get("min_speed_mps", 0.0))
    max_speed = float(request.max_speed_mps if request.max_speed_mps is not None else sc.get("max_speed_mps", 3.0))
    snr_db_list = [float(v) for v in (request.snr_db_values or sc.get("snr_db_range", [0.0, 5.0, 10.0]))]
    channel_model_type = str(sc.get("channel_model", "CDL")).upper()
    seed = int(request.seed)
    num_tx_ant = int(sc.get("num_tx_ant", 1))
    num_rx_ant = int(sc.get("num_rx_ant", 1))
    direction = str(sc.get("direction", "uplink"))

    experiment_id = make_id("exp")
    gen_ts = utc_now_iso()

    t0 = time.perf_counter()
    _set_reproducible_seed(seed)

    # OFDM resource grid determines symbol duration & sampling frequency
    rg = ResourceGrid(
        num_ofdm_symbols=num_ofdm_symbols,
        fft_size=num_subcarriers,
        subcarrier_spacing=scs,
        num_tx=int(sc.get("num_tx", 1)),
        num_streams_per_tx=1,
        precision="single",
        device=device_used,
    )
    frequencies = subcarrier_frequencies(
        num_subcarriers=num_subcarriers,
        subcarrier_spacing=scs,
        precision="single",
        device=device_used,
    )
    sampling_freq = 1.0 / float(rg.ofdm_symbol_duration)

    h_batches: list[np.ndarray] = []
    snr_batches: list[float] = []
    model_label = channel_model_type
    axis_labels: list[str]
    antenna_config: dict[str, Any] = {
        "num_tx": int(sc.get("num_tx", 1)),
        "num_rx": int(sc.get("num_rx", 1)),
        "num_tx_ant": num_tx_ant,
        "num_rx_ant": num_rx_ant,
    }
    rt_summary: dict[str, Any] | None = None

    with torch.no_grad():
        if channel_model_type == "AWGN":
            awgn = AWGN(precision="single", device=device_used)
            axis_labels = ["run_idx", "rx_ant", "tx_ant", "symbol_idx", "subcarrier_idx"]
            for snr_db in snr_db_list:
                # Unit-power complex signal + AWGN noise matching requested SNR
                no = float(10.0 ** (-snr_db / 10.0))
                x_unit = torch.complex(
                    torch.ones((batch_size, num_rx_ant, num_tx_ant, num_ofdm_symbols, num_subcarriers), device=device_used, dtype=torch.float32),
                    torch.zeros((batch_size, num_rx_ant, num_tx_ant, num_ofdm_symbols, num_subcarriers), device=device_used, dtype=torch.float32),
                )
                y_noisy = awgn(x_unit, no)
                h_batches.append(y_noisy.detach().cpu().numpy())
                snr_batches.extend([snr_db] * batch_size)
        elif channel_model_type == "TDL":
            tdl_variant = str(request.tdl_model or sc.get("tdl_model", "A")).upper()
            model_label = f"TDL-{tdl_variant}"
            tdl = TDL(
                model=tdl_variant,
                delay_spread=delay_spread,
                carrier_frequency=carrier_freq,
                min_speed=min_speed,
                max_speed=max_speed,
                num_rx_ant=num_rx_ant,
                num_tx_ant=num_tx_ant,
                precision="single",
                device=device_used,
            )
            axis_labels = [
                "run_idx",
                "rx_idx",
                "rx_ant",
                "tx_idx",
                "tx_ant",
                "symbol_idx",
                "subcarrier_idx",
            ]
            for snr_db in snr_db_list:
                a, tau = tdl(
                    batch_size=batch_size,
                    num_time_steps=num_ofdm_symbols,
                    sampling_frequency=sampling_freq,
                )
                h_freq = cir_to_ofdm_channel(frequencies, a, tau, normalize=True)
                # Ensure exact complex64 CPU numpy array
                h_batches.append(h_freq.detach().cpu().numpy().astype(np.complex64))
                snr_batches.extend([snr_db] * batch_size)
        elif channel_model_type == "CDL":
            cdl_variant = str(request.cdl_model or sc.get("cdl_model", "B")).upper()
            model_label = f"CDL-{cdl_variant}"
            ut_array = AntennaArray(
                num_rows=1,
                num_cols=num_tx_ant,
                polarization="single",
                polarization_type="V",
                antenna_pattern="omni",
                carrier_frequency=carrier_freq,
                device=device_used,
                precision="single",
            )
            bs_array = AntennaArray(
                num_rows=1,
                num_cols=num_rx_ant,
                polarization="single",
                polarization_type="V",
                antenna_pattern="38.901",
                carrier_frequency=carrier_freq,
                device=device_used,
                precision="single",
            )
            antenna_config.update(
                {
                    "ut_polarization": "single",
                    "ut_pattern": "omni",
                    "bs_polarization": "single",
                    "bs_pattern": "38.901",
                    "direction": direction,
                }
            )
            cdl = CDL(
                model=cdl_variant,
                delay_spread=delay_spread,
                carrier_frequency=carrier_freq,
                ut_array=ut_array,
                bs_array=bs_array,
                direction=direction,
                min_speed=min_speed,
                max_speed=max_speed,
                precision="single",
                device=device_used,
            )
            axis_labels = [
                "run_idx",
                "rx_idx",
                "rx_ant",
                "tx_idx",
                "tx_ant",
                "symbol_idx",
                "subcarrier_idx",
            ]
            for snr_db in snr_db_list:
                a, tau = cdl(
                    batch_size=batch_size,
                    num_time_steps=num_ofdm_symbols,
                    sampling_frequency=sampling_freq,
                )
                h_freq = cir_to_ofdm_channel(frequencies, a, tau, normalize=True)
                h_batches.append(h_freq.detach().cpu().numpy().astype(np.complex64))
                snr_batches.extend([snr_db] * batch_size)
        elif channel_model_type == "RAY_TRACING":
            import sionna.rt as rt

            scene_name = str(sc.get("rt_scene", "simple_street_canyon"))
            scene_ref = getattr(rt.scene, scene_name, None)
            if scene_ref is None:
                raise ValueError(f"Unknown Sionna RT built-in scene: '{scene_name}'")
            model_label = f"RT-{scene_name}"
            scene = rt.load_scene(scene_ref)
            scene.frequency = carrier_freq
            scene.tx_array = rt.PlanarArray(
                num_rows=1,
                num_cols=num_tx_ant,
                vertical_spacing=0.5,
                horizontal_spacing=0.5,
                pattern="iso",
                polarization="V",
            )
            scene.rx_array = rt.PlanarArray(
                num_rows=1,
                num_cols=num_rx_ant,
                vertical_spacing=0.5,
                horizontal_spacing=0.5,
                pattern="iso",
                polarization="V",
            )
            tx = rt.Transmitter(name="tx_bs", position=[0.0, 0.0, 20.0])
            rx = rt.Receiver(name="rx_ue", position=[15.0, 5.0, 1.5])
            scene.add(tx)
            scene.add(rx)

            solver = rt.PathSolver()
            rt_freqs = rt.subcarrier_frequencies(num_subcarriers, scs)
            axis_labels = [
                "run_idx",
                "rx_idx",
                "rx_ant",
                "tx_idx",
                "tx_ant",
                "symbol_idx",
                "subcarrier_idx",
            ]
            delays_ns: list[float] = []
            aoa_phi_deg: list[float] = []
            aod_phi_deg: list[float] = []
            total_paths = 0

            # Sweep deterministic Rx positions along the street canyon
            rng_rt = np.random.default_rng(seed)
            for snr_db in snr_db_list:
                for b_idx in range(batch_size):
                    rx.position = [
                        float(12.0 + b_idx * 6.0 + rng_rt.uniform(-0.8, 0.8)),
                        float(rng_rt.uniform(-4.0, 8.0)),
                        1.5,
                    ]
                    paths = solver(scene=scene, max_depth=3, samples_per_src=20000, seed=seed + b_idx)
                    cfr = paths.cfr(
                        frequencies=rt_freqs,
                        sampling_frequency=sampling_freq,
                        num_time_steps=num_ofdm_symbols,
                        normalize=True,
                        out_type="torch",
                    )
                    h_batches.append(cfr.detach().cpu().numpy().astype(np.complex64))
                    snr_batches.append(snr_db)

                    tau_np = np.asarray(paths.tau.numpy()).reshape(-1)
                    phi_r_np = np.asarray(paths.phi_r.numpy()).reshape(-1)
                    phi_t_np = np.asarray(paths.phi_t.numpy()).reshape(-1)
                    valid_tau = tau_np[tau_np >= 0]
                    if valid_tau.size > 0:
                        total_paths += int(valid_tau.size)
                        delays_ns.append(float(np.mean(valid_tau) * 1e9))
                    if phi_r_np.size > 0:
                        aoa_phi_deg.append(float(np.degrees(np.mean(phi_r_np))))
                    if phi_t_np.size > 0:
                        aod_phi_deg.append(float(np.degrees(np.mean(phi_t_np))))

            rt_summary = {
                "scene": scene_name,
                "mitsuba_variant": str(rt.mi.variant()),
                "total_valid_paths_traced": total_paths,
                "mean_path_delay_ns": round(float(np.mean(delays_ns)), 3) if delays_ns else None,
                "mean_aoa_azimuth_deg": round(float(np.mean(aoa_phi_deg)), 2) if aoa_phi_deg else None,
                "mean_aod_azimuth_deg": round(float(np.mean(aod_phi_deg)), 2) if aod_phi_deg else None,
            }
            antenna_config.update({"rt_pattern": "iso", "rt_polarization": "V"})
        else:
            raise ValueError(f"Unsupported channel_model '{channel_model_type}' in scenario '{request.scenario_id}'.")

    if device_used.startswith("cuda"):
        torch.cuda.synchronize()
    exec_time_s = round(time.perf_counter() - t0, 4)

    # Concatenate across SNR runs while keeping original spatial/time/freq axes intact
    h_all = np.concatenate(h_batches, axis=0).astype(np.complex64)
    snr_all = np.asarray(snr_batches, dtype=np.float32)

    if request.inject_faults and h_all.size >= 10:
        # Inject controlled faults directly into the generated Sionna tensor/SNR metadata
        # so users can verify SignalTrust error detection on Sionna outputs.
        flat = h_all.reshape(-1)
        flat[0] = np.complex64(complex(np.nan, 0.25))
        flat[1] = np.complex64(complex(0.15, np.inf))
        flat[2] = np.complex64(complex(280.0, -140.0))
        h_all = flat.reshape(h_all.shape)
        if snr_all.size >= 1:
            snr_all[0] = 145.0

    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"{experiment_id}_{request.scenario_id}_sionna.npz"

    meta_for_npz = {
        "experiment_id": experiment_id,
        "scenario_id": request.scenario_id,
        "channel_model": model_label,
        "random_seed": seed,
        "tensor_axis_labels": axis_labels,
        "original_shape": list(h_all.shape),
        "data_origin": DataOriginType.SYNTHETIC_SIMULATION.value,
    }
    np.savez_compressed(
        npz_path,
        h_freq=h_all,
        snr_db=snr_all,
        metadata_json=np.array(json.dumps(meta_for_npz)),
    )
    content_hash = sha256_file(npz_path)

    manifest = ExperimentManifest(
        experiment_id=experiment_id,
        scenario_id=request.scenario_id,
        generation_timestamp=gen_ts,
        random_seed=seed,
        snr_db_config=snr_db_list,
        channel_model=model_label,
        antenna_config=antenna_config,
        simulation_parameters={
            "batch_size_per_snr": batch_size,
            "num_subcarriers": num_subcarriers,
            "num_ofdm_symbols": num_ofdm_symbols,
            "carrier_frequency_hz": carrier_freq,
            "subcarrier_spacing_hz": scs,
            "delay_spread_s": delay_spread,
            "min_speed_mps": min_speed,
            "max_speed_mps": max_speed,
            "sampling_frequency_hz": sampling_freq,
            "precision": "complex64",
            "sionna_config_device": str(sn_phy.config.device),
            **({"ray_tracing_summary": rt_summary} if rt_summary else {}),
        },
        software_versions=_software_versions(device_used),
        data_dimensions={
            "total_complex_samples": int(h_all.size),
            "num_snr_points": len(snr_db_list),
            "runs_total": int(h_all.shape[0]),
        },
        tensor_shape=list(h_all.shape),
        tensor_axis_labels=axis_labels,
        complex_dtype="complex64",
        source_type="sionna_npz",
        data_origin=DataOriginType.SYNTHETIC_SIMULATION,
        schema_version=str(sim_cfg.get("schema_version", "1.0.0")),
        device_used=device_used,
        execution_time_s=exec_time_s,
        record_count=int(h_all.size),
        content_hash_sha256=content_hash,
        raw_file_path=str(npz_path),
        notes=request.notes,
    )
    return npz_path, manifest
