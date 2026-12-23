"""Quick environment & GPU verification helper for RADIX."""

from __future__ import annotations

import platform
import sys


def main() -> int:
    print(f"Python: {platform.python_version()} ({sys.executable})")
    try:
        import torch

        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            print(f"VRAM: {props.total_memory / (1024**3):.2f} GiB | Compute Cap: {props.major}.{props.minor}")
    except Exception as exc:
        print(f"PyTorch check failed: {exc}")
        return 1

    try:
        import sionna
        import sionna.phy as sn_phy

        print(f"Sionna: {getattr(sionna, '__version__', 'installed')}")
        print(f"Sionna PHY module: {sn_phy.__name__}")
    except Exception as exc:
        print(f"Sionna check failed: {exc}")
        return 1

    for pkg in ("numpy", "pandas", "pyarrow", "duckdb", "h5py", "fastapi", "pydantic", "sklearn", "yaml"):
        try:
            mod = __import__(pkg)
            print(f"{pkg}: {getattr(mod, '__version__', 'ok')}")
        except Exception as exc:
            print(f"{pkg}: MISSING ({exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
