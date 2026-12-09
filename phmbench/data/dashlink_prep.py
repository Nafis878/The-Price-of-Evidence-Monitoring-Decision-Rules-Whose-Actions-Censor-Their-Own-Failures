"""Convert NASA DASHlink "Sample Flight Data" (Tail 687) flights into one row per (flight, engine).

Each raw ``.mat`` file is one flight of a four-engine regional jet. Every variable is a struct with
``data`` (samples), ``Rate`` (Hz), ``Units`` and ``Description``; signals have different rates.
The file name gives the tail number and start time (``687YYYYMMDDhhmm``). Per engine k (1..4)
we keep the engine identity and usage counters (ESN_k, ECYC_k, EHRS_k) and, for each engine
signal, the flight max plus mean/std over stable cruise. Cruise is the time the pressure altitude is within 3% of the flight's maximum and above 15,000 ft. Flight-level context
(start time, duration, max altitude, cruise Mach, TAT, SAT, CAS) is repeated on each row.

Output per archive: ``<archive>_engine_flights.parquet`` (float32 values).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

ENGINE_SIGNALS = ["EGT", "N1", "N2", "FF", "VIB", "OIT", "OIP", "PLA"]
ENGINE_IDS = ["ESN", "ECYC", "EHRS"]
CONTEXT = ["MACH", "TAT", "SAT", "CAS"]
CRUISE_FRACTION, CRUISE_MIN_FT = 0.97, 15_000


def _load(path):
    d = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    return {k: v for k, v in d.items() if not k.startswith("__")}


def _series(v):
    x = np.atleast_1d(np.asarray(v.data, dtype=np.float64))
    return x, float(v.Rate)


def _on_grid(v, t):
    """Sample a signal at times t (seconds) by nearest earlier sample."""
    x, r = _series(v)
    idx = np.clip((t * r).astype(np.int64), 0, len(x) - 1)
    return x[idx]


def _first(d, name):
    if name not in d:
        return np.nan
    x, _ = _series(d[name])
    x = x[np.isfinite(x) & (x != 0)]
    return float(np.median(x)) if len(x) else np.nan


def flight_rows(path) -> list[dict]:
    d = _load(path)
    alt, ra = _series(d["ALT"])
    t = np.arange(len(alt)) / ra                      # common time grid at the altitude rate
    max_alt = float(np.nanmax(alt)) if len(alt) else np.nan
    cruise = (alt >= CRUISE_FRACTION * max_alt) & (alt > CRUISE_MIN_FT)
    stem = Path(path).stem                            # e.g. 687200103200323 = tail 687, 2001-03-20 03:23
    base = {
        "flight": stem, "tail": stem[:3],
        "start": pd.to_datetime(stem[3:15], format="%Y%m%d%H%M", errors="coerce"),
        "duration_s": float(len(alt) / ra), "max_alt": max_alt, "cruise_s": float(cruise.sum() / ra),
    }
    for c in CONTEXT:
        if c in d:
            g = _on_grid(d[c], t)
            base[f"{c}_cruise_mean"] = float(np.nanmean(g[cruise])) if cruise.any() else np.nan
    rows = []
    for k in range(1, 5):
        row = dict(base, engine=k)
        for s in ENGINE_IDS:
            row[s] = _first(d, f"{s}_{k}")
        for s in ENGINE_SIGNALS:
            name = f"{s}_{k}"
            if name not in d:
                continue
            x, _ = _series(d[name])
            row[f"{s}_max"] = float(np.nanmax(x)) if len(x) else np.nan
            if cruise.any():
                g = _on_grid(d[name], t)[cruise]
                row[f"{s}_cruise_mean"], row[f"{s}_cruise_std"] = float(np.nanmean(g)), float(np.nanstd(g))
        rows.append(row)
    return rows


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    num = df.columns.difference(["flight", "tail", "start", "engine"])
    df[num] = df[num].astype(np.float32)
    df["engine"] = df["engine"].astype(np.int8)
    return df.sort_values(["flight", "engine"]).reset_index(drop=True)
