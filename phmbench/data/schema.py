"""The one data structure every phmbench domain is converted into: a ``Fleet`` of asset lifecycles.

A fleet is two plain tables, so it stays readable from any language and any future tool:

``assets``  one row per asset (engine unit, battery cell)
    asset_id        unique string, e.g. ``"cmapss/FD001/train/u1"``
    domain          e.g. ``"turbofan"``, ``"battery"``
    source          dataset name, e.g. ``"cmapss"``, ``"ncmapss"``, ``"severson"``
    subset          sub-dataset / fleet, e.g. ``"FD001"``, ``"DS02"``, ``"batch_2017-06-30"``
    split           the source's own split, e.g. ``"train"``, ``"test"``, ``"dev"``
    eol             life index at which the asset reaches end of life (failure); NaN if unknown
    observed_until  last life index present in ``steps`` (< eol for truncated test trajectories)
    + any ``meta.*`` columns (static descriptors, e.g. charging policy parameters)

``steps``   one row per (asset_id, t), sorted by asset then t
    asset_id, t     t = life index (flight cycle, load cycle, charge cycle), strictly increasing
    w.*             operating context: set by the mission, not by the maintenance rule
    x.*             observations a deployed rule/predictor may use
    h.*             hidden ground truth (health parameters, health state). Never given to rules or
                    predictors; used only for simulation, diagnosis and evaluation.

RUL is not stored; it is ``eol - t`` and is computed on demand, so it can never disagree with eol.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ("w", "x", "h")
ASSET_COLUMNS = ["asset_id", "domain", "source", "subset", "split", "eol", "observed_until"]


@dataclass(frozen=True)
class Trajectory:
    """Read-only view of one asset's life."""
    asset_id: str
    t: np.ndarray
    w: pd.DataFrame
    x: pd.DataFrame
    h: pd.DataFrame
    eol: float
    info: dict = field(default_factory=dict)

    @property
    def rul(self) -> np.ndarray:
        return self.eol - self.t

    def __len__(self) -> int:
        return len(self.t)


@dataclass(frozen=True)
class Fleet:
    assets: pd.DataFrame
    steps: pd.DataFrame
    notes: tuple[str, ...] = ()      # data-handling decisions made while loading (kept with results)

    # ---- construction --------------------------------------------------------------------
    @staticmethod
    def build(assets: pd.DataFrame, steps: pd.DataFrame, notes=()) -> "Fleet":
        steps = steps.sort_values(["asset_id", "t"], kind="stable").reset_index(drop=True)
        steps["t"] = steps["t"].astype(np.int32)
        last = steps.groupby("asset_id", sort=False)["t"].max()
        assets = assets.copy()
        assets["observed_until"] = assets["asset_id"].map(last).astype(float)
        assets["eol"] = assets["eol"].astype(float)
        assets = assets[ASSET_COLUMNS + [c for c in assets.columns if c not in ASSET_COLUMNS]]
        fleet = Fleet(assets.sort_values("asset_id", kind="stable").reset_index(drop=True), steps, tuple(notes))
        fleet.validate()
        return fleet

    @staticmethod
    def concat(fleets: list["Fleet"]) -> "Fleet":
        return Fleet.build(pd.concat([f.assets for f in fleets], ignore_index=True),
                           pd.concat([f.steps for f in fleets], ignore_index=True),
                           tuple(n for f in fleets for n in f.notes))

    def validate(self) -> None:
        a, s = self.assets, self.steps
        missing = [c for c in ASSET_COLUMNS if c not in a.columns]
        if missing:
            raise ValueError(f"assets table lacks {missing}")
        if a["asset_id"].duplicated().any():
            raise ValueError("duplicate asset_id")
        bad = [c for c in s.columns if c not in ("asset_id", "t") and c.split(".", 1)[0] not in ROLES]
        if bad:
            raise ValueError(f"step columns must start with w./x./h.: {bad}")
        if not s["asset_id"].isin(a["asset_id"]).all():
            raise ValueError("steps reference unknown assets")
        if (s.groupby("asset_id", sort=False)["t"].diff().dropna() <= 0).any():
            raise ValueError("t must be strictly increasing within each asset")
        known = a["eol"].notna()
        if (a.loc[known, "observed_until"] > a.loc[known, "eol"]).any():
            raise ValueError("an asset has steps after its end of life")

    # ---- access ----------------------------------------------------------------------------
    def cols(self, role: str) -> list[str]:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        return [c for c in self.steps.columns if c.startswith(role + ".")]

    @property
    def ids(self) -> list[str]:
        return self.assets["asset_id"].tolist()

    def rul(self) -> pd.Series:
        """True RUL for every step row (NaN where the end of life is unknown)."""
        eol = self.steps["asset_id"].map(self.assets.set_index("asset_id")["eol"])
        return (eol - self.steps["t"]).rename("rul")

    def trajectory(self, asset_id: str) -> Trajectory:
        rows = self.steps[self.steps["asset_id"] == asset_id]
        info = self.assets.set_index("asset_id").loc[asset_id].to_dict()
        return Trajectory(asset_id, rows["t"].to_numpy(),
                          *(rows[self.cols(r)].reset_index(drop=True) for r in ROLES),
                          eol=float(info["eol"]), info=info)

    def __iter__(self):
        for aid, rows in self.steps.groupby("asset_id", sort=False):
            info = self._info.get(aid)
            yield Trajectory(aid, rows["t"].to_numpy(),
                             *(rows[self.cols(r)].reset_index(drop=True) for r in ROLES),
                             eol=float(info["eol"]), info=info)

    @property
    def _info(self) -> dict:
        return self.assets.set_index("asset_id").to_dict("index")

    def __len__(self) -> int:
        return len(self.assets)

    def select(self, ids=None, **equals) -> "Fleet":
        """Sub-fleet by asset ids and/or equality on asset columns, e.g. ``select(subset="FD001")``."""
        mask = pd.Series(True, index=self.assets.index)
        if ids is not None:
            mask &= self.assets["asset_id"].isin(list(ids))
        for k, v in equals.items():
            vals = v if isinstance(v, (list, tuple, set)) else [v]
            mask &= self.assets[k].isin(vals)
        a = self.assets[mask]
        return Fleet(a.reset_index(drop=True),
                     self.steps[self.steps["asset_id"].isin(a["asset_id"])].reset_index(drop=True), self.notes)

    def describe(self) -> pd.DataFrame:
        g = self.assets.groupby(["source", "subset", "split"])
        return g.agg(assets=("asset_id", "size"), eol_known=("eol", lambda e: int(e.notna().sum())),
                     median_life=("eol", "median"), median_observed=("observed_until", "median"))

    # ---- storage ---------------------------------------------------------------------------
    def save(self, folder) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.assets.to_parquet(folder / "assets.parquet", index=False)
        self.steps.to_parquet(folder / "steps.parquet", index=False, compression="zstd")
        (folder / "notes.json").write_text(json.dumps(list(self.notes), indent=1))

    @staticmethod
    def load(folder) -> "Fleet":
        folder = Path(folder)
        notes = json.loads((folder / "notes.json").read_text()) if (folder / "notes.json").exists() else []
        return Fleet.build(pd.read_parquet(folder / "assets.parquet"), pd.read_parquet(folder / "steps.parquet"), notes)
