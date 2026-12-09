"""Load each source dataset (as produced by ``phmbench.data.fetch``) into a ``Fleet``.

    from phmbench.data.load import load
    fleet = load("cmapss", subsets=["FD001"])            # or "phm08", "ncmapss", "severson"

The data folder is ``$PHMBENCH_DATA`` if set, else ``./data``. Every non-obvious data-handling
choice is recorded in ``fleet.notes`` so it travels with the results.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from phmbench.data.schema import Fleet


def data_root(root=None) -> Path:
    return Path(root or os.environ.get("PHMBENCH_DATA", "data"))


# --------------------------------------------------------------------------------------------
# C-MAPSS (Saxena et al., 2008) and PHM08: same simulator, same text format
# --------------------------------------------------------------------------------------------
CMAPSS_SETTINGS = ["w.alt_kft", "w.Mach", "w.TRA"]
CMAPSS_SENSORS = ["T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr", "Ps30", "phi",
                  "NRf", "NRc", "BPR", "farB", "htBleed", "Nf_dmd", "PCNfR_dmd", "W31", "W32"]


def _read_cmapss_txt(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :26]
    df.columns = ["unit", "t"] + CMAPSS_SETTINGS + ["x." + s for s in CMAPSS_SENSORS]
    return df


def _cmapss_like(frames, source, notes) -> Fleet:
    steps, assets = [], []
    for subset, split, df, rul_after_last in frames:
        df = df.copy()
        df["asset_id"] = [f"{source}/{subset}/{split}/u{u}" for u in df["unit"]]
        last = df.groupby("unit")["t"].max()
        for i, (unit, t_last) in enumerate(last.items()):
            eol = t_last + (rul_after_last[i] if rul_after_last is not None else 0)
            assets.append({"asset_id": f"{source}/{subset}/{split}/u{unit}", "domain": "turbofan",
                           "source": source, "subset": subset, "split": split, "eol": eol})
        steps.append(df.drop(columns="unit"))
    return Fleet.build(pd.DataFrame(assets), pd.concat(steps, ignore_index=True), notes)


def load_cmapss(subsets=("FD001", "FD002", "FD003", "FD004"), splits=("train", "test"), root=None) -> Fleet:
    """Train units run to failure (RUL 0 at the last cycle). Test units are cut short; their end of
    life is the last cycle plus the RUL given in ``RUL_FD00x.txt``."""
    folder = data_root(root) / "cmapss"
    frames = []
    for fd in subsets:
        if "train" in splits:
            frames.append((fd, "train", _read_cmapss_txt(folder / f"train_{fd}.txt"), None))
        if "test" in splits:
            rul = pd.read_csv(folder / f"RUL_{fd}.txt", header=None).iloc[:, 0].to_numpy()
            frames.append((fd, "test", _read_cmapss_txt(folder / f"test_{fd}.txt"), rul))
    notes = ["cmapss: train eol = last cycle (RUL 0 at last cycle); test eol = last cycle + RUL_FD00x"]
    return _cmapss_like(frames, "cmapss", notes)


def load_phm08(root=None) -> Fleet:
    """PHM08 challenge: only ``train.txt`` (218 units, run to failure) has public ground truth."""
    df = _read_cmapss_txt(data_root(root) / "phm08" / "train.txt")
    return _cmapss_like([("PHM08", "train", df, None)], "phm08",
                        ["phm08: only train.txt has ground truth; test/final_test are unlabeled and not loaded"])


# --------------------------------------------------------------------------------------------
# N-CMAPSS (Arias Chao et al., 2021), per-flight tables from ncmapss_prep
# --------------------------------------------------------------------------------------------
NCMAPSS_W = ["alt", "Mach", "TRA", "T2"]
NCMAPSS_XS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
NCMAPSS_XV = ["T40", "P30", "P45", "W21", "W22", "W25", "W31", "W32", "W48", "W50", "SmFan", "SmLPC", "SmHPC", "phi"]
NCMAPSS_T = ["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod", "HPC_eff_mod",
             "HPC_flow_mod", "HPT_eff_mod", "HPT_flow_mod", "LPT_eff_mod", "LPT_flow_mod"]
_NC_FILE = re.compile(r"N-CMAPSS_(DS\d+[a-z]?)(?:-\d+)?_(\w+?)_flights\.parquet$")


def _ncmapss_columns(cols) -> dict:
    ren = {"cycle": "t", "n_samples": "w.flight_s", "Fc": "w.Fc", "hs": "h.hs"}
    for c in cols:
        base = c.rsplit("_", 1)[0] if c.rsplit("_", 1)[-1] in ("mean", "std", "min", "max") else c
        if base in NCMAPSS_W:
            ren[c] = "w." + c
        elif base in NCMAPSS_XS:
            ren[c] = "x." + c
        elif base in NCMAPSS_XV:
            ren[c] = "h.virtual_" + c          # model-derived virtual sensors: not available in service
        elif c in NCMAPSS_T:
            ren[c] = "h." + c
    return ren


def load_ncmapss(subsets=None, splits=("dev", "test"), root=None) -> Fleet:
    """One step per flight. Sensors X_s are observable; health parameters T, health state hs and
    virtual sensors X_v are hidden (``h.*``). eol = cycle + RUL, which is constant per unit."""
    folder = data_root(root) / "ncmapss"
    steps, assets = [], []
    for p in sorted(folder.glob("N-CMAPSS_*_flights.parquet")):
        m = _NC_FILE.search(p.name)
        if not m:
            continue
        subset, split = m.group(1), m.group(2)
        if (subsets and subset not in subsets) or split not in splits:
            continue
        df = pd.read_parquet(p)
        eol = (df["cycle"] + df["RUL"]).groupby(df["unit"])
        if (eol.max() - eol.min()).abs().max() > 0.5:
            raise ValueError(f"{p.name}: cycle + RUL is not constant within a unit")
        df["asset_id"] = [f"ncmapss/{subset}/{split}/u{u}" for u in df["unit"]]
        for unit, e in eol.first().items():
            assets.append({"asset_id": f"ncmapss/{subset}/{split}/u{unit}", "domain": "turbofan", "source": "ncmapss",
                           "subset": subset, "split": split, "eol": float(e),
                           "meta.Fc": int(df.loc[df["unit"] == unit, "Fc"].mode().iloc[0])})
        steps.append(df.drop(columns=["unit", "RUL"]).rename(columns=_ncmapss_columns(df.columns)))
    if not assets:
        raise FileNotFoundError(f"no N-CMAPSS flight tables in {folder}")
    notes = ["ncmapss: one step per flight (mean/std/min/max over the flight); X_v virtual sensors, "
             "health parameters T and hs are hidden (h.*); eol = cycle + RUL"]
    return Fleet.build(pd.DataFrame(assets), pd.concat(steps, ignore_index=True), notes)


# --------------------------------------------------------------------------------------------
# Severson et al. (2019) LFP/graphite fast-charging cells
# --------------------------------------------------------------------------------------------
SEVERSON_BATCHES = {"batch_2017-05-12": "b1", "batch_2017-06-30": "b2", "batch_2018-04-12": "b3",
                    "batch_2019-01-24": "b4"}
# Curation used by Severson et al. (their "Load Data" notebook), giving the standard 124 cells:
SEVERSON_DROP = {"b1": [8, 10, 12, 13, 22],            # never reached 80% capacity
                 "b3": [2, 23, 32, 37, 42, 43]}        # noisy channels
SEVERSON_CONTINUED = [(0, 7, 662), (1, 8, 981), (2, 9, 1060), (3, 15, 208), (4, 16, 482)]  # b1 cell, b2 cell, added life
# Policy strings that are truncated in the source file itself (the raw ``policy`` field agrees).
SEVERSON_POLICY_FIX = {"80%)-3.6C": "3.6C(80%)-3.6C", "80%)-4C": "4C(80%)-4C", "4C(31%)-5": "4C(31%)-5C"}
_POLICY = re.compile(r"^(?P<c1>[\d.]+)C\((?P<q1>[\d.]+)%\)-(?P<c2>[\d.]+)C")
NOMINAL_AH = 1.1


def parse_policy(s: str) -> tuple[float, float, float]:
    """'3.6C(80%)-3.6C' -> (C1=3.6, Q1=80, C2=3.6). NaNs if the string has another form."""
    m = _POLICY.match(SEVERSON_POLICY_FIX.get(s, s))
    return tuple(float(m.group(g)) for g in ("c1", "q1", "c2")) if m else (np.nan, np.nan, np.nan)


def _dq_features(qd: np.ndarray, cycles: np.ndarray, ref_cycle: int = 10) -> pd.DataFrame:
    """Online version of the Severson ΔQ(V) features: ΔQ_t(V) = Q_t(V) - Q_ref(V), for t > ref."""
    out = pd.DataFrame({"t": cycles, "x.dQ_logvar": np.nan, "x.dQ_min": np.nan, "x.dQ_mean": np.nan})
    ref = np.flatnonzero(cycles == ref_cycle)
    if len(ref):
        d = qd - qd[ref[0]]
        later = cycles > ref_cycle
        out.loc[later, "x.dQ_logvar"] = np.log10(np.var(d[later], axis=1) + 1e-12)
        out.loc[later, "x.dQ_min"] = d[later].min(axis=1)
        out.loc[later, "x.dQ_mean"] = d[later].mean(axis=1)
    return out


def load_severson(batches=("batch_2017-05-12", "batch_2017-06-30", "batch_2018-04-12"),
                  curated: bool = True, root=None) -> Fleet:
    """One step per charge/discharge cycle up to end of life (first cycle below 80% of 1.1 Ah, i.e.
    the source's ``cycle_life``). Charging policy parameters are context (w.C1, w.Q1, w.C2)."""
    folder = data_root(root) / "battery_severson"
    present = [b for b in batches if (folder / f"{b}_cells.parquet").exists()]
    if not present:
        raise FileNotFoundError(f"no Severson batches in {folder}")
    notes = [f"severson: batches {present}; eol = cycle_life (80% of {NOMINAL_AH} Ah); "
             "dQ(V) features relative to cycle 10; truncated policy strings repaired: "
             f"{SEVERSON_POLICY_FIX}"]
    cells, summ, curves = {}, {}, {}
    for b in present:
        c = pd.read_parquet(folder / f"{b}_cells.parquet")
        s = pd.read_parquet(folder / f"{b}_summary.parquet")
        z = np.load(folder / f"{b}_curves.npz", allow_pickle=False)
        for _, row in c.iterrows():
            key = (SEVERSON_BATCHES[b], int(row["index"]))
            cells[key] = dict(row, batch=b)
            summ[key] = s[s["cell"] == row["cell"]].drop(columns="cell").reset_index(drop=True)
            sel = z["cell"] == row["cell"]
            curves[key] = (z["Qdlin"][sel], z["cycle_index"][sel] + 1)   # curve index i is summary cycle i+1

    if curated:
        for bk, idx in SEVERSON_DROP.items():
            for i in idx:
                cells.pop((bk, i), None)
        for i1, i2, add in SEVERSON_CONTINUED:
            k1, k2 = ("b1", i1), ("b2", i2)
            if k2 in cells and k1 in cells:          # glue the batch-2 continuation onto the batch-1 cell
                n1 = len(summ[k1])
                tail = summ[k2].copy()
                tail["cycle"] = tail["cycle"] + n1
                summ[k1] = pd.concat([summ[k1], tail], ignore_index=True)
                q1, cy1 = curves[k1]
                q2, cy2 = curves[k2]
                curves[k1] = (np.concatenate([q1, q2]), np.concatenate([cy1, cy2 + n1]))
                cells[k1]["cycle_life"] = cells[k1]["cycle_life"] + add
            cells.pop(k2, None)                      # never a separate cell
        if "batch_2017-05-12" not in present and "batch_2017-06-30" in present:
            notes.append("severson: batch-2 cells 7,8,9,15,16 continue batch-1 cells and were dropped "
                         "because batch 1 is not loaded")

    assets, steps = [], []
    shifted = 0
    for (bk, i), row in sorted(cells.items()):
        aid = f"severson/{row['batch']}/c{i}"
        c1, q1, c2 = parse_policy(row["policy"])
        eol = row["cycle_life"]
        s = summ[(bk, i)].rename(columns={"cycle": "t"})
        s = s.rename(columns={c: "x." + c for c in s.columns if c != "t"})
        s["t"] = s["t"].round().astype(int)
        s = s.drop_duplicates("t")
        qd, cyc = curves[(bk, i)]
        s = s.merge(_dq_features(qd, cyc), on="t", how="left")
        if np.isfinite(eol):
            s = s[s["t"] <= eol]
            # the source summary often stops one cycle before cycle_life: the cell crossed 80% during
            # its last recorded cycle, so that cycle is its end of life (run-to-failure, off by <= 1)
            if len(s) and s["t"].max() == eol - 1:
                eol, shifted = float(s["t"].max()), shifted + 1
        assets.append({"asset_id": aid, "domain": "battery", "source": "severson", "subset": row["batch"],
                       "split": "all", "eol": eol, "meta.policy": SEVERSON_POLICY_FIX.get(row["policy"], row["policy"])})
        s["w.C1"], s["w.Q1"], s["w.C2"] = c1, q1, c2
        s.insert(0, "asset_id", aid)
        steps.append(s)
    if shifted:
        notes.append(f"severson: {shifted} cells' summaries end one cycle before cycle_life; their eol is the "
                     "last recorded cycle (cycle_life - 1)")
    return Fleet.build(pd.DataFrame(assets), pd.concat(steps, ignore_index=True), notes)


LOADERS = {"cmapss": load_cmapss, "phm08": load_phm08, "ncmapss": load_ncmapss, "severson": load_severson}


def load(name: str, **kw) -> Fleet:
    if name not in LOADERS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(LOADERS)}")
    return LOADERS[name](**kw)
