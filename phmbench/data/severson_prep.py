"""Convert a raw Severson et al. (2019) / MATR battery batch (.mat, MATLAB v7.3) into compact files.

Per batch ``<name>`` this writes:

* ``<name>_cells.parquet``: one row per cell, with its charging policy, cycle life and cycle count.
* ``<name>_summary.parquet``: one row per (cell, cycle) with the per-cycle summary values
  (IR, QCharge, QDischarge, Tavg, Tmin, Tmax, chargetime, cycle).
* ``<name>_curves.npz``: discharge capacity ``Qdlin`` and temperature ``Tdlin`` interpolated on
  the fixed voltage grid (3.6 V to 2.0 V), kept at every ``curve_stride``-th grid point
  (1000 to 100 points), as float32 arrays aligned with ``cell`` and ``cycle_index``.

The barcode and channel_id fields are MATLAB string objects that h5py can't decode, so they
are skipped. MATLAB stores empty arrays as a 2-element placeholder; those cycles are dropped
from the curves.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

GRID_POINTS = 1000


def _text(f: h5py.File, ref) -> str:
    return np.asarray(f[ref]).astype(np.uint16).tobytes().decode("utf-16-le")


def _scalar(f: h5py.File, ref) -> float:
    v = np.asarray(f[ref]).ravel()
    return float(v[0]) if v.size == 1 else float("nan")


def _voltage_grid(f: h5py.File, b: h5py.Group) -> np.ndarray:
    """The batch's own Vdlin grid; falls back to the documented 3.6 V to 2.0 V, 1000 points."""
    if "Vdlin" in b:
        arr = np.asarray(b["Vdlin"])
        if arr.dtype == object:  # stored as a reference
            arr = np.asarray(f[arr.ravel()[0]])
        arr = arr.ravel().astype(np.float32)
        if arr.size == GRID_POINTS:
            return arr
    return np.linspace(3.6, 2.0, GRID_POINTS).astype(np.float32)


def process_batch(mat_path: Path, out_dir: Path, name: str, curve_stride: int = 10) -> list[Path]:
    mat_path, out_dir = Path(mat_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, summaries = [], []
    curve_cell, curve_cycle, qd, td = [], [], [], []
    with h5py.File(mat_path, "r") as f:
        b = f["batch"]
        grid = _voltage_grid(f, b)
        n_cells = b["summary"].shape[0]
        for i in range(n_cells):
            cell_id = f"{name}_c{i}"
            s = f[b["summary"][i, 0]]
            summary = {k: np.asarray(s[k]).ravel() for k in s.keys()}
            n = min(len(v) for v in summary.values())
            sdf = pd.DataFrame({k: v[:n].astype(np.float32) for k, v in summary.items()})
            sdf.insert(0, "cell", cell_id)
            summaries.append(sdf)

            cyc = f[b["cycles"][i, 0]]
            n_cyc = cyc["Qdlin"].shape[0] if "Qdlin" in cyc else 0
            for j in range(n_cyc):
                q = np.asarray(f[cyc["Qdlin"][j, 0]]).ravel()
                t = np.asarray(f[cyc["Tdlin"][j, 0]]).ravel() if "Tdlin" in cyc else np.full(GRID_POINTS, np.nan)
                if q.size != GRID_POINTS or t.size != GRID_POINTS:
                    continue  # empty / malformed cycle
                curve_cell.append(i)
                curve_cycle.append(j)
                qd.append(q[::curve_stride].astype(np.float32))
                td.append(t[::curve_stride].astype(np.float32))

            cells.append({
                "cell": cell_id,
                "batch": name,
                "index": i,
                "policy": _text(f, b["policy_readable"][i, 0]) if "policy_readable" in b else "",
                "cycle_life": _scalar(f, b["cycle_life"][i, 0]) if "cycle_life" in b else float("nan"),
                "n_summary_cycles": n,
                "n_curve_cycles": n_cyc,
            })

    written = [out_dir / f"{name}_cells.parquet", out_dir / f"{name}_summary.parquet", out_dir / f"{name}_curves.npz"]
    pd.DataFrame(cells).to_parquet(written[0], compression="zstd", index=False)
    pd.concat(summaries, ignore_index=True).to_parquet(written[1], compression="zstd", index=False)
    width = GRID_POINTS // curve_stride + (GRID_POINTS % curve_stride > 0)
    np.savez_compressed(
        written[2],
        cell=np.array([f"{name}_c{i}" for i in curve_cell]),
        cycle_index=np.asarray(curve_cycle, dtype=np.int32),
        Qdlin=np.stack(qd) if qd else np.zeros((0, width), np.float32),
        Tdlin=np.stack(td) if td else np.zeros((0, width), np.float32),
        voltage_grid=grid[::curve_stride],
    )
    return written
