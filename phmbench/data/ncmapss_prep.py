"""Convert raw N-CMAPSS .h5 files into two compact Parquet tables per file and split.

* ``<stem>_<split>_flights.parquet``: one row per (unit, cycle), i.e. per flight. Operating
  conditions and sensors (W, X_s, X_v) get mean/std/min/max over the flight; health
  parameters (T) get the flight mean; RUL, flight class and health state are carried along.
* ``<stem>_<split>_ts10s.parquet``: the 1 Hz series kept at every 10th sample (0.1 Hz).

All values are float32 (identifiers are integers). Raw arrays are ``<G>_<split>`` with
G in {W, X_s, X_v, T, Y, A}; column names come from ``<G>_var`` when the file has them,
otherwise from the published N-CMAPSS variable lists below. The PHM 2021 challenge validation
file has only A, W and X_s and no ``_var`` arrays, so the defaults matter there.

Files are processed one engine unit at a time (rows of a unit are contiguous), so memory use
stays at a few hundred MB even for the 16.7M-row validation file.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

GROUPS = ("W", "X_s", "X_v", "T", "Y", "A")
DEFAULT_NAMES = {
    "W": ["alt", "Mach", "TRA", "T2"],
    "X_s": ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"],
    "X_v": ["T40", "P30", "P45", "W21", "W22", "W25", "W31", "W32", "W48", "W50",
            "SmFan", "SmLPC", "SmHPC", "phi"],
    "T": ["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod", "HPC_eff_mod",
          "HPC_flow_mod", "HPT_eff_mod", "HPT_flow_mod", "LPT_eff_mod", "LPT_flow_mod"],
    "Y": ["RUL"],
    "A": ["unit", "cycle", "Fc", "hs"],
}
KEY = ["unit", "cycle"]
DOWNSAMPLE = 10  # keep every 10th 1 Hz sample


def splits_in(f: h5py.File) -> list[str]:
    """Split suffixes present in the file, e.g. ['dev', 'test'] or ['val']."""
    return sorted(k[len("A_"):] for k in f.keys() if k.startswith("A_") and k != "A_var")


def _names(f: h5py.File, group: str, width: int) -> list[str]:
    key = f"{group}_var"
    if group == "Y":
        names = ["RUL"]
    elif key in f:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in np.asarray(f[key]).ravel()]
    else:
        names = DEFAULT_NAMES[group]
    if len(names) != width:
        raise ValueError(f"{group}: {width} columns in data but {len(names)} names: {names}")
    return names


def split_layout(f: h5py.File, split: str) -> dict[str, list[str]]:
    """Column names of each group present in this split."""
    layout = {}
    for g in GROUPS:
        key = f"{g}_{split}"
        if key in f:
            d = f[key]
            layout[g] = _names(f, g, 1 if d.ndim == 1 else d.shape[1])
    if "A" not in layout:
        raise ValueError(f"split {split!r} has no A_{split} (unit/cycle) array")
    return layout


def unit_ranges(f: h5py.File, split: str) -> list[tuple[int, int]]:
    """[start, stop) row ranges of consecutive rows sharing one unit number."""
    unit = np.asarray(f[f"A_{split}"][:, 0])
    cuts = np.flatnonzero(np.diff(unit)) + 1
    edges = np.concatenate([[0], cuts, [len(unit)]])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def read_rows(f: h5py.File, split: str, layout: dict[str, list[str]], start: int, stop: int) -> pd.DataFrame:
    """Rows [start, stop) of one split as float32 columns (A columns as int32)."""
    cols = {}
    for g, names in layout.items():
        arr = np.asarray(f[f"{g}_{split}"][start:stop], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        for i, n in enumerate(names):
            cols[n] = arr[:, i].astype(np.int32) if g == "A" else arr[:, i]
    return pd.DataFrame(cols)


def flight_table(df: pd.DataFrame, layout: dict[str, list[str]]) -> pd.DataFrame:
    """One row per (unit, cycle)."""
    signals = [c for g in ("W", "X_s", "X_v") for c in layout.get(g, [])]
    agg = {c: ["mean", "std", "min", "max"] for c in signals}
    for c in layout.get("T", []):
        agg[c] = ["mean"]
    for c in layout.get("Y", []):
        agg[c] = ["first"]
    for c in layout["A"]:
        if c not in KEY:
            agg[c] = ["min"]  # Fc is constant per flight; hs=0 if the flight is in the degraded phase
    grouped = df.groupby(KEY, sort=True)
    out = grouped.agg(agg)
    out.columns = [f"{c}_{s}" if c in signals else c for c, s in out.columns]
    out.insert(0, "n_samples", grouped.size().astype(np.int32))
    out = out.reset_index()
    float_cols = out.columns[out.dtypes == np.float64]
    out[float_cols] = out[float_cols].astype(np.float32)
    return out


def downsampled(df: pd.DataFrame, every: int = DOWNSAMPLE) -> pd.DataFrame:
    """Every ``every``-th sample of each flight, with the within-flight second index ``t``."""
    t = df.groupby(KEY, sort=False).cumcount().to_numpy()
    keep = t % every == 0
    out = df.loc[keep].reset_index(drop=True)
    out.insert(2, "t", t[keep].astype(np.int32))
    return out


class _Appender:
    """Append DataFrames with one fixed schema to a zstd-compressed Parquet file."""

    def __init__(self, path: Path):
        self.path, self.writer = path, None

    def write(self, df: pd.DataFrame):
        table = pa.Table.from_pandas(df, preserve_index=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, table.schema, compression="zstd")
        self.writer.write_table(table.cast(self.writer.schema))

    def close(self):
        if self.writer is not None:
            self.writer.close()


def process_file(h5_path: Path, out_dir: Path) -> list[Path]:
    """Write the flight and 0.1 Hz tables for every split in one N-CMAPSS file."""
    h5_path, out_dir = Path(h5_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with h5py.File(h5_path, "r") as f:
        for split in splits_in(f):
            layout = split_layout(f, split)
            paths = [out_dir / f"{h5_path.stem}_{split}_{name}.parquet" for name in ("flights", "ts10s")]
            flights, series = _Appender(paths[0]), _Appender(paths[1])
            try:
                for start, stop in unit_ranges(f, split):
                    df = read_rows(f, split, layout, start, stop)
                    flights.write(flight_table(df, layout))
                    series.write(downsampled(df))
                    del df
            finally:
                flights.close()
                series.close()
            written += paths
    return written
