"""Predictor-free emergency shield: an end-of-life *envelope* on self-baselined sensors.

The shield must stay trustworthy exactly when a shift has made the predictor stale, so it reads only
raw sensors, each measured against the asset's *own* healthy baseline:

* discrete operating regimes (few distinct rounded contexts, e.g. C-MAPSS): per-regime baseline
  mean/sd from the asset's first ``base`` steps in that regime, so condition offsets cancel even for
  conditions never seen in training;
* continuous context (e.g. N-CMAPSS flight statistics): a ridge regression of the sensor on the
  context, fitted on the asset's own first ``base`` steps; the residual is the degradation signal;
* no context variation (e.g. batteries): deviation from the asset's own first ``base`` steps.

From run-to-failure training assets (the predictor's training set, never calibration or stream) it
learns each informative sensor's degradation direction (|Spearman rho| with age >= ``min_rho``) and
the level reached ``k_crit`` steps before failure (lower ``q``-quantile across assets). The score at a
step is the fraction of informative sensors at or beyond that level (trailing mean over ``smooth``
steps); the shield fires when the score >= ``frac``. Everything is causal (uses the past only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from phmbench.data.schema import Fleet, Trajectory


class EnvelopeShield:
    column = "s.env"            # frame column: 1 - score, so "fires when <= 1 - frac" fits shield_step

    def __init__(self, k_crit: int = 3, base: int = 30, smooth: int = 5, min_rho: float = 0.5, q: float = 0.25,
                 frac: float = 0.5, ridge: float = 10.0, max_regimes: int = 20):
        self.k_crit, self.base, self.smooth, self.min_rho, self.q = k_crit, base, smooth, min_rho, q
        self.frac, self.ridge, self.max_regimes = frac, ridge, max_regimes

    @property
    def threshold(self) -> float:
        return 1.0 - self.frac

    # ---- self-baselined degradation signals -------------------------------------------------
    def _signals(self, traj: Trajectory) -> pd.DataFrame:
        x = traj.x[self.xcols].astype(float).reset_index(drop=True)
        w = traj.w[self.wcols].astype(float).reset_index(drop=True) if self.wcols else pd.DataFrame(index=x.index)
        n, b = len(x), min(self.base, len(x))
        out = pd.DataFrame(index=x.index, columns=self.xcols, dtype=float)
        if self.mode == "regimes":
            reg = w.round(0).astype(str).agg("|".join, axis=1) if self.wcols else pd.Series("0", index=x.index)
            for _, idx in x.groupby(reg).groups.items():
                idx = np.sort(np.asarray(idx))
                early = idx[idx < max(b, 1)]
                if len(early) < 3:                     # regime first visited late: use its first visits
                    early = idx[: max(3, min(len(idx), 5))]
                mu, sd = x.loc[early].mean(), x.loc[early].std().fillna(0) + 1e-6
                out.loc[idx] = ((x.loc[idx] - mu) / sd).to_numpy()
        elif self.mode == "regress":
            W = np.column_stack([np.ones(n), ((w - w.iloc[:b].mean()) / (w.iloc[:b].std() + 1e-6)).to_numpy()])
            Wb = W[:b]
            beta = np.linalg.solve(Wb.T @ Wb + self.ridge * np.eye(W.shape[1]), Wb.T @ x.iloc[:b].to_numpy())
            res = x.to_numpy() - W @ beta
            sd = res[:b].std(0) + 1e-6
            out[:] = res / sd
        else:
            mu, sd = x.iloc[:b].mean(), x.iloc[:b].std().fillna(0) + 1e-6
            out[:] = ((x - mu) / sd).to_numpy()
        return out.astype(float).rolling(self.smooth, min_periods=1).mean()

    # ---- fit / score -------------------------------------------------------------------------
    def fit(self, fleet: Fleet, ids) -> "EnvelopeShield":
        sub = fleet.select(list(ids))
        steps = sub.steps
        self.xcols = [c for c in sub.cols("x") if steps[c].notna().mean() > 0.9 and steps[c].std() > 1e-8]
        self.wcols = [c for c in sub.cols("w") if steps[c].notna().all() and steps[c].std() > 1e-8]
        combos = steps[self.wcols].round(0).drop_duplicates() if self.wcols else steps.iloc[:1]
        self.mode = ("none" if not self.wcols else "regimes" if len(combos) <= self.max_regimes else "regress")
        sig = {tr.asset_id: (self._signals(tr), tr) for tr in sub if np.isfinite(tr.eol) and len(tr) > self.base}
        self.dirs, self.levels = {}, {}
        for c in self.xcols:
            rhos = [spearmanr(np.arange(len(s)), s[c], nan_policy="omit").correlation for s, _ in sig.values()]
            rho = np.nanmean(rhos) if len(rhos) else np.nan
            if not np.isfinite(rho) or abs(rho) < self.min_rho:
                continue
            d = float(np.sign(rho))
            lv = [d * s[c].iloc[len(s) - 1 - self.k_crit] for s, tr in sig.values() if len(s) > self.k_crit]
            lv = [v for v in lv if np.isfinite(v)]
            if lv:
                self.dirs[c], self.levels[c] = d, float(np.quantile(lv, self.q))
        if not self.dirs:
            raise ValueError("EnvelopeShield found no informative sensor")
        return self

    def score(self, traj: Trajectory) -> np.ndarray:
        """Fraction of informative sensors at or beyond their end-of-life level, per step."""
        s = self._signals(traj)
        hits = np.mean([(self.dirs[c] * s[c].to_numpy() >= self.levels[c]) for c in self.dirs], axis=0)
        return hits

    def column_values(self, traj: Trajectory) -> np.ndarray:
        return 1.0 - self.score(traj)
