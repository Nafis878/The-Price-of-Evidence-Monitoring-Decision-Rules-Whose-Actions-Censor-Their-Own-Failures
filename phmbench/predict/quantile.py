"""Quantile RUL predictors. Every predictor maps an asset's history to RUL quantiles at each step.

Contract: ``predict_steps(traj)`` returns one row per step with columns ``p.q<k>``; row i may use
only steps 0..i (causal). ``check_causal`` verifies this empirically.

``GBMQuantile`` (reference baseline, CPU):
* operating-condition normalisation: each x.* is regressed on the w.* columns with a small GBM fitted
  on early life only (first ``healthy_steps`` steps of every training asset, no labels used); the
  residual is the condition-free signal. A sensor is normalised only if the conditions explain at
  least ``min_r2`` of its early-life variance on held-out assets (so single-condition data is untouched).
* causal features: residual now, trailing mean over 5 and 20 steps, trailing slope over 20 steps,
  and age t.
* targets: RUL clipped at ``cap`` (piecewise-linear RUL, standard since Heimes 2008); one LightGBM
  quantile model per quantile, sorted afterwards so quantiles never cross.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phmbench.data.schema import Fleet, Trajectory


class GBMQuantile:
    def __init__(self, quantiles=(0.1, 0.5, 0.9), cap: float | None = None, healthy_steps: int = 30,
                 n_estimators: int = 300, learning_rate: float = 0.05, num_leaves: int = 31, seed: int = 0,
                 min_r2: float = 0.3):
        self.quantiles, self.cap, self.healthy_steps, self.min_r2 = tuple(quantiles), cap, healthy_steps, min_r2
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                           random_state=seed, verbose=-1, min_child_samples=20, boost_from_average=False,
                           n_jobs=1, deterministic=True, force_row_wise=True)   # bit-reproducible (D25)
        self.norm, self.models, self.xcols, self.wcols = {}, {}, [], []

    @property
    def name(self) -> str:
        return f"gbm-quantile(q={self.quantiles},cap={self.cap})"

    # ---- features --------------------------------------------------------------------------
    def _residuals(self, x: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.xcols:
            v = x[c].to_numpy(dtype=float)
            out[c] = v - self.norm[c].predict(w[self.wcols].to_numpy(dtype=float)) if c in self.norm else v
        return pd.DataFrame(out)

    def _features(self, traj: Trajectory) -> pd.DataFrame:
        r = self._residuals(traj.x, traj.w)
        feats = {"t": traj.t.astype(float)}
        idx = pd.Series(np.arange(len(r), dtype=float))
        for c in self.xcols:
            s = r[c]
            feats[c] = s.to_numpy()
            feats[c + "_m5"] = s.rolling(5, min_periods=1).mean().to_numpy()
            feats[c + "_m20"] = s.rolling(20, min_periods=1).mean().to_numpy()
            mi, ms = idx.rolling(20, min_periods=2).mean(), s.rolling(20, min_periods=2).mean()
            cov = (idx * s).rolling(20, min_periods=2).mean() - mi * ms
            var = (idx * idx).rolling(20, min_periods=2).mean() - mi * mi
            feats[c + "_slope20"] = (cov / var.replace(0, np.nan)).to_numpy()
        return pd.DataFrame(feats)

    # ---- fit / predict ---------------------------------------------------------------------
    def fit(self, fleet: Fleet, ids=None) -> "GBMQuantile":
        import lightgbm as lgb
        sub = fleet if ids is None else fleet.select(ids)
        sub = sub.select(sub.assets.loc[sub.assets["eol"].notna(), "asset_id"])
        steps = sub.steps
        self.xcols = [c for c in sub.cols("x") if steps[c].notna().mean() > 0.5 and steps[c].std() > 1e-8]
        self.wcols = [c for c in sub.cols("w") if steps[c].notna().all() and steps[c].std() > 1e-8]
        if self.wcols:
            early = steps.groupby("asset_id", sort=False).head(self.healthy_steps)
            ids = early["asset_id"].unique()
            held = early["asset_id"].isin(ids[::4])                       # every 4th asset held out
            for c in self.xcols:
                ok = early[c].notna()
                W, v = early[self.wcols].to_numpy(float), early[c].to_numpy(float)
                m = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, num_leaves=15, verbose=-1, random_state=0,
                                      n_jobs=1, deterministic=True, force_row_wise=True)
                m.fit(W[ok & ~held], v[ok & ~held])
                resid = v[ok & held] - m.predict(W[ok & held])
                r2 = 1 - resid.var() / max(v[ok & held].var(), 1e-12)
                if r2 >= self.min_r2:                                    # keep only if conditions explain the sensor
                    self.norm[c] = m.fit(W[ok], v[ok])
        if self.cap is None:
            self.cap = float(np.quantile(sub.assets["eol"], 0.5) * 0.6)
        X, y = [], []
        for tr in sub:
            X.append(self._features(tr))
            y.append(np.minimum(tr.rul, self.cap))
        X, y = pd.concat(X, ignore_index=True), np.concatenate(y)
        self.feature_names = list(X.columns)
        for q in self.quantiles:
            self.models[q] = lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(X.to_numpy(float), y)
        return self

    def predict_steps(self, traj: Trajectory) -> pd.DataFrame:
        X = self._features(traj)[self.feature_names].to_numpy(float)
        preds = np.sort(np.column_stack([self.models[q].predict(X) for q in self.quantiles]), axis=1)
        return pd.DataFrame(preds, columns=[f"p.q{int(round(q * 100)):02d}" for q in self.quantiles])


def check_causal(predictor, traj: Trajectory, cut: int, seed: int = 0) -> bool:
    """True if predictions for steps < cut are unchanged when every step >= cut is replaced by noise."""
    base = predictor.predict_steps(traj)
    rng = np.random.default_rng(seed)
    x = traj.x.astype(float)
    x.iloc[cut:] = rng.normal(size=x.iloc[cut:].shape) * 100
    w = traj.w.copy()
    altered = Trajectory(traj.asset_id, traj.t, w, x, traj.h, traj.eol, traj.info)
    return bool(np.allclose(base.iloc[:cut].to_numpy(), predictor.predict_steps(altered).iloc[:cut].to_numpy()))


def interval_report(predictor, fleet: Fleet, ids=None) -> dict:
    """Classic prediction metrics on fully known assets: RMSE of the median (on capped RUL), coverage."""
    sub = fleet if ids is None else fleet.select(ids)
    err, cover, n = [], [], 0
    for tr in sub:
        if not np.isfinite(tr.eol):
            continue
        p = predictor.predict_steps(tr)
        y = np.minimum(tr.rul, predictor.cap)
        cols = list(p.columns)
        err.append(p[cols[len(cols) // 2]].to_numpy() - y)
        cover.append((p[cols[0]].to_numpy() <= y) & (y <= p[cols[-1]].to_numpy()))
    err, cover = np.concatenate(err), np.concatenate(cover)
    return {"rmse_median": float(np.sqrt(np.mean(err ** 2))), "coverage_outer": float(cover.mean())}
