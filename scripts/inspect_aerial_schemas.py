"""Utility to inspect NVIDIA Aerial (pyAerial / cuPHY) HDF5 test-vector keys & dtypes."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/inspect_aerial_schemas.py <path-to-test-vector.h5>")
        return 1
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"File not found: {path}")
        return 1

    print(f"Inspecting: {path}")
    with h5py.File(path, "r") as f:
        if f.attrs:
            print("Root attributes:", dict(f.attrs))

        def _visit(name: str, obj) -> None:
            if isinstance(obj, h5py.Dataset):
                print(f"  Dataset: {name:40s} shape={str(obj.shape):20s} dtype={obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"  Group:   {name}")

        f.visititems(_visit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
