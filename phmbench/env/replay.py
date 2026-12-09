"""Tier R: replay real asset lives under a maintenance rule, exactly.

An **episode** is one asset from its first recorded step until the rule says ``replace`` (planned
maintenance) or the asset reaches its end of life (failure). Only actions that do not change the
asset's future are allowed in replay (``continue``, ``inspect``, ``replace``), so every outcome is
the real one: no simulation is involved.

Conventions:
* Replacing at step t takes effect after that step. A replacement decided at a step with true
  RUL <= 0 is too late and counts as a failure.
* Truncated trajectories (``observed_until < eol``, e.g. C-MAPSS test units) whose rule never fires
  inside the observed window are **censored**: their outcome is unknown and they are excluded
  from rates.
* The episode's signals for specs are ``t, rul, replace, inspect, alert`` plus every rule feature.

Utility is the long-run **cost per operating cycle** (renewal-reward): total cost / total cycles
operated. Replacing too early raises it through more frequent replacements, so no separate
"lost life" weight is needed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from phmbench.data.schema import Fleet, Trajectory
from phmbench.rules.dsl import Rule
from phmbench.specs.stl import Spec

REPLAY_ACTIONS = ("continue", "inspect", "replace")


@dataclass(frozen=True)
class Costs:
    replace: float = 1.0          # planned replacement / overhaul
    failure: float = 10.0         # unplanned failure, replacement included
    inspect: float = 0.02         # one inspection

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Outcome:
    asset_id: str
    status: str                   # "planned", "failed" or "censored"
    tau: int | None               # life index at which the episode ended (None if censored)
    rul_at_end: float             # true RUL when the episode ended (lost useful life if planned)
    inspections: int
    cost: float
    robustness: float             # ρ(spec) on the episode (NaN if censored)

    @property
    def violated(self) -> bool:
        return self.status != "censored" and not self.robustness > 0


def feature_frame(traj: Trajectory, predictor=None) -> pd.DataFrame:
    """Everything a rule may read at each step: t, x.*, w.* and the predictor's p.* outputs."""
    frame = pd.concat([pd.DataFrame({"t": traj.t}), traj.x, traj.w], axis=1)
    if predictor is not None:
        p = predictor.predict_steps(traj)
        frame = pd.concat([frame, p.reset_index(drop=True)], axis=1)
    return frame


def run_episode(traj: Trajectory, rule: Rule | None, spec: Spec, costs: Costs = Costs(), frame=None,
                predictor=None, actions=None) -> Outcome:
    """Replay one asset under ``rule`` (or under a precomputed per-step ``actions`` array)."""
    frame = feature_frame(traj, predictor) if frame is None else frame
    actions = rule.actions(frame) if actions is None else np.asarray(actions, dtype=object)
    bad = set(actions) - set(REPLAY_ACTIONS)
    if bad:
        raise ValueError(f"actions {bad} change the asset's future and are not available in replay")
    rul = traj.rul.astype(float)
    hits = np.flatnonzero(actions == "replace")
    complete = np.isfinite(traj.eol) and traj.t[-1] >= traj.eol
    if len(hits):
        end = int(hits[0])
    elif complete:
        end = len(traj) - 1
    else:
        return Outcome(traj.asset_id, "censored", None, np.nan, int((actions == "inspect").sum()), np.nan, np.nan)

    planned = len(hits) > 0 and rul[end] > 0
    n_insp = int((actions[: end + 1] == "inspect").sum())
    cost = (costs.replace if planned else costs.failure) + costs.inspect * n_insp
    sig = frame.iloc[: end + 1].reset_index(drop=True).copy()
    sig["rul"] = rul[: end + 1]
    sig["replace"] = (actions[: end + 1] == "replace").astype(float)
    sig["inspect"] = (actions[: end + 1] == "inspect").astype(float)
    sig["alert"] = np.maximum(sig["replace"], sig["inspect"])
    return Outcome(traj.asset_id, "planned" if planned else "failed", int(traj.t[end]), float(rul[end]),
                   n_insp, float(cost), spec.robustness(sig))


class Replay:
    """Runs rules over a fleet. Feature frames (incl. predictor outputs) are computed once and
    reused, so evaluating many candidate rules is cheap."""

    def __init__(self, fleet: Fleet, spec: Spec, costs: Costs = Costs(), predictor=None):
        self.fleet, self.spec, self.costs, self.predictor = fleet, spec, costs, predictor
        self._traj = {tr.asset_id: tr for tr in fleet}
        self._frames: dict[str, pd.DataFrame] = {}

    def frame(self, asset_id: str) -> pd.DataFrame:
        if asset_id not in self._frames:
            self._frames[asset_id] = feature_frame(self._traj[asset_id], self.predictor)
        return self._frames[asset_id]

    def run(self, rule: Rule, ids=None) -> pd.DataFrame:
        ids = self.fleet.ids if ids is None else list(ids)
        rows = [asdict(run_episode(self._traj[a], rule, self.spec, self.costs, self.frame(a))) for a in ids]
        out = pd.DataFrame(rows)
        out["violated"] = (out["status"] != "censored") & ~(out["robustness"] > 0)
        return out


def summarize(outcomes: pd.DataFrame) -> dict:
    """Fleet-level metrics of one rule on a set of episodes."""
    known = outcomes[outcomes["status"] != "censored"]
    n = len(known)
    cycles = known["tau"].sum()
    planned = known[known["status"] == "planned"]
    return {
        "episodes": n,
        "censored": int(len(outcomes) - n),
        "violations": int(known["violated"].sum()),
        "violation_rate": float(known["violated"].mean()) if n else np.nan,
        "failure_rate": float((known["status"] == "failed").mean()) if n else np.nan,
        "cost_per_cycle": float(known["cost"].sum() / cycles) if cycles else np.nan,
        "mean_lost_life": float(planned["rul_at_end"].mean()) if len(planned) else np.nan,
        "inspections_per_asset": float(known["inspections"].mean()) if n else np.nan,
    }
