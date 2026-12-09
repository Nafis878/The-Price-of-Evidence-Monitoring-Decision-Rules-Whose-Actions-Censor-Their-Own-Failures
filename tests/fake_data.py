"""Small synthetic files with the same internal layout as the real datasets (for tests only)."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from phmbench.data.ncmapss_prep import DEFAULT_NAMES


def fake_ncmapss(path: Path, splits=("dev", "test"), with_names=True, groups=("W", "X_s", "X_v", "T", "Y", "A"),
                 units=2, cycles=3, seconds=25, seed=0) -> int:
    """Write an N-CMAPSS-like .h5; flights have ``seconds`` + cycle samples. Returns rows per split."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, units + 1):
        for c in range(1, cycles + 1):
            for _ in range(seconds + c):
                rows.append((u, c, 1 + (u % 3), int(c < cycles)))
    a = np.asarray(rows, dtype=np.float64)
    n = len(a)
    with h5py.File(path, "w") as f:
        for s in splits:
            for g in groups:
                if g == "A":
                    data = a
                elif g == "Y":
                    data = (cycles - a[:, 1:2]).astype(np.float64)
                else:
                    data = rng.normal(size=(n, len(DEFAULT_NAMES[g])))
                f.create_dataset(f"{g}_{s}", data=data)
        if with_names:
            for g in groups:
                if g != "Y":
                    f.create_dataset(f"{g}_var", data=np.array([x.encode() for x in DEFAULT_NAMES[g]]))
    return n


def fake_matr(path: Path, n_cells=3, n_cycles=6, seed=0) -> None:
    """Write a MATR-like MATLAB v7.3 struct: batch fields hold object references, as in the real files."""
    rng = np.random.default_rng(seed)
    ref = h5py.special_dtype(ref=h5py.Reference)
    with h5py.File(path, "w") as f:
        refs = f.create_group("#refs#")
        k = [0]

        def put(arr):
            k[0] += 1
            return refs.create_dataset(f"r{k[0]}", data=arr).ref

        def text(s):
            return np.frombuffer(s.encode("utf-16-le"), dtype=np.uint16).reshape(-1, 1)

        b = f.create_group("batch")
        fields = {name: b.create_dataset(name, shape=(n_cells, 1), dtype=ref)
                  for name in ("summary", "cycles", "cycle_life", "policy_readable")}
        b.create_dataset("Vdlin", data=np.linspace(3.6, 2.0, 1000).reshape(-1, 1))
        for i in range(n_cells):
            s = refs.create_group(f"summary{i}")
            for key in ("IR", "QCharge", "QDischarge", "Tavg", "Tmax", "Tmin", "chargetime", "cycle"):
                s.create_dataset(key, data=rng.normal(size=(1, n_cycles)))
            fields["summary"][i, 0] = s.ref
            c = refs.create_group(f"cycles{i}")
            for key in ("Qdlin", "Tdlin"):
                d = c.create_dataset(key, shape=(n_cycles, 1), dtype=ref)
                for j in range(n_cycles):
                    # cycle 0 is MATLAB's empty-array placeholder, as in the real 2017 batch
                    d[j, 0] = put(np.zeros(2, np.uint64) if j == 0 else rng.normal(size=(1, 1000)))
            fields["cycles"][i, 0] = c.ref
            fields["cycle_life"][i, 0] = put(np.array([[100.0 + i]]))
            fields["policy_readable"][i, 0] = put(text(f"3.6C(80%)-3.{i}C"))
