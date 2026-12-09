"""Teardown-free observation of a preventive rule: the preventive censoring paradox.

A preventive rule replaces an asset at its trigger step tau, so the asset's true remaining life at
replacement is never seen (no teardown). The safety spec "replaced with at least k cycles left" is
violated iff RUL(tau) < k, but after a planned replacement that event is *hidden*: only in-service
failures (the rule never triggered before end of life) are observed.

Audit design (randomized micro-delay). At the trigger, with a predictable propensity p_i (a function
of what was observed up to tau), the replacement is postponed by k-1 steps. During the delay an
emergency *shield* replaces the asset immediately if the shield feature (default: the predictor's
lower RUL quantile) drops to k_crit or below. The audit then reveals

    V+_i = 1{failure in (tau, tau+k-1]} OR 1{shield fires in (tau, tau+k-1] before failure}
         = violation OR near-miss,

because surviving to tau+k-1 without failure means RUL(tau) >= k. A shield abort is counted as a
near-miss: the shield removes exactly the units about to fail, so treating aborts as safe would bias
the estimate downward (positivity fails there). V+ >= V, and V+ is what certificates and monitors
control when there is no teardown.

Observed loss (inverse propensity weighted), unbiased for V+ given the history up to tau:

    L_i = 1                      if the asset failed before the rule triggered (visible failure)
    L_i = A_i * V+_i / p_i       otherwise, A_i ~ Bernoulli(p_i) drawn at tau.

L_i lies in [0, 1/p_min]; the ClaimDetector's bets 1 + lam (L - eps), lam < 1/eps, stay
non-negative, so it is an anytime-valid detector for E[V+] > eps without teardown labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MODES = ("teardown", "ipcw", "failures", "imputed")


@dataclass(frozen=True)
class AuditDesign:
    """``mode``: ``teardown`` (oracle: true V revealed), ``ipcw`` (randomized audits, this module),
    ``failures`` (naive: only in-service failures count) or ``imputed`` (predictor's median RUL at
    replacement used as a pseudo-label). Propensity ``p``; with ``border`` = (lo, hi), units whose
    ``border_feature`` at the trigger lies in [lo, hi] are audited with ``p_border`` instead."""
    mode: str = "ipcw"
    p: float = 0.1
    p_border: float | None = None
    border: tuple | None = None
    border_feature: str = "p.q10"
    shield_feature: str | None = "p.q10"
    k_crit: float = 2.0
    extra_shields: tuple = ()        # more (feature, threshold) shields, e.g. (("s.env", 0.5),)
    impute_feature: str = "p.q50"
    # after a revocation, assets under the safe default are explored on an ascending *age ladder*: each is
    # kept in service up to a horizon h (or until the shield fires), h starts one step above the safe
    # default age and rises by ``ladder_step`` (default: the margin k) only past horizons that earlier
    # explored assets were seen to survive; a failure freezes the ladder at (failure age - k). The
    # revoked predictor is never trusted to make exploration safe.
    explore: bool = True
    ladder_step: int | None = None
    ladder_confirm: int = 3          # survivors needed at the current horizon before climbing
    # fraction of post-revocation assets explored (the rest stay on the safe default). Exploration is
    # the price of recertification evidence: an explored asset violates the margin whenever its life
    # ends within k of the horizon, so exploring everyone spends margin on the whole fleet.
    explore_frac: float = 1.0
    # margin guard during exploration: also replace an explored asset once ``shield_feature`` <= this
    # (e.g. the margin k). Recertification bounds only need the observed end, so validity is unchanged;
    # when the predictor is still informative it stops the margin spend, when it is stale the ladder
    # horizon still bounds exploration.
    explore_guard: float | None = None
    # verify-on-alarm: while the monitor's label-free channels are in alarm (TwoChannel(on_alarm=
    # "verify")), new triggers are audited with propensity at least ``p_alarm``. The alarm state at
    # the trigger is part of the observed history, so the propensity stays predictable (Lemma 5).
    p_alarm: float | None = None
    # centered IPCW loss (needs a detector that accepts losses below 0, e.g. BettingClaimDetector with
    # loss_min = min_loss()): L = c + A (V+ - c) / p with c = ``center`` (the certificate's eps), so an
    # unaudited asset gives L = c, i.e. a bet factor of exactly 1, instead of the 0 of plain IPCW, which
    # bleeds capital (1 - lam eps) on every unaudited asset. Still E[L - c | past] = E[V+] - c.
    center: float | None = None

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 0 < self.p <= 1 or (self.p_border is not None and not 0 < self.p_border <= 1):
            raise ValueError("propensities must lie in (0, 1]")

    def min_loss(self) -> float:
        """Smallest possible observed loss (for the detector's bet cap)."""
        if self.mode != "ipcw" or self.center is None:
            return 0.0
        p_min = min(self.p, self.p_border) if self.p_border is not None else self.p
        return self.center - self.center / p_min

    def propensity(self, frame: pd.DataFrame, tau: int) -> float:
        if self.border is not None and self.p_border is not None and self.border_feature in frame:
            v = float(frame[self.border_feature].iloc[tau])
            if self.border[0] <= v <= self.border[1]:
                return self.p_border
        return self.p


def first_trigger(actions) -> int | None:
    hits = np.flatnonzero(np.asarray(actions, dtype=object) == "replace")
    return int(hits[0]) if len(hits) else None


def shield_step(frame: pd.DataFrame, design: AuditDesign, lo: int, hi: int) -> int | None:
    """First step index in [lo, hi] where any shield fires (None if never / no shield). Shields are
    (feature, threshold) pairs firing when feature <= threshold: the predictor's lower quantile
    (``shield_feature``/``k_crit``) and ``extra_shields`` such as the predictor-free envelope."""
    if lo > hi:
        return None
    pairs = ([(design.shield_feature, design.k_crit)] if design.shield_feature else []) + list(design.extra_shields)
    first = None
    for f, thr in pairs:
        if f not in frame:
            continue
        hit = np.flatnonzero(frame[f].to_numpy(float)[lo: hi + 1] <= thr)
        if len(hit) and (first is None or lo + int(hit[0]) < first):
            first = lo + int(hit[0])
    return first


def explore_actions(frame: pd.DataFrame, design: AuditDesign, horizon: int | None = None) -> np.ndarray:
    """Keep the asset in service up to ``horizon`` steps (1-based; None = no limit), replacing earlier
    if the shield fires."""
    n = len(frame)
    acts = np.array(["continue"] * n, dtype=object)
    stop = n - 1 if horizon is None else min(max(int(horizon), 1), n) - 1
    s = shield_step(frame, design, 0, stop)
    if design.explore_guard is not None and design.shield_feature in frame:
        g = np.flatnonzero(frame[design.shield_feature].to_numpy(float)[: stop + 1] <= design.explore_guard)
        if len(g) and (s is None or int(g[0]) < s):
            s = int(g[0])
    stop = s if s is not None else (stop if horizon is not None else None)
    if stop is not None:
        acts[stop:] = "replace"
    return acts


@dataclass
class Observation:
    tau: int | None          # trigger step index of the rule (None: never triggered before end of life)
    violated: bool           # true V of the rule (RUL at trigger < k, or failure before trigger)
    vplus: bool              # violation or near-miss (shield would fire in the margin window)
    audited: bool
    propensity: float
    loss: float              # what the monitor sees
    exec_actions: np.ndarray  # actions actually executed (audit delay, shield)
    shield_abort: bool


def observe(rul: np.ndarray, frame: pd.DataFrame, actions, k: int, design: AuditDesign, rng,
            p_floor: float | None = None) -> Observation:
    """Simulate teardown-free observation of one asset under ``actions`` (from the rule). ``p_floor``
    (predictable, e.g. ``p_alarm`` while in alarm) raises the audit propensity."""
    actions = np.asarray(actions, dtype=object)
    n = len(actions)
    tau = first_trigger(actions)
    end_idx = int(np.flatnonzero(rul <= 0)[0]) if (rul <= 0).any() else None  # failure step index
    if tau is None or (end_idx is not None and tau >= end_idx):
        # the rule never triggered while the asset was alive: an in-service failure, always visible
        failed = end_idx is not None
        return Observation(None, failed, failed, False, 1.0, float(failed), actions, False)
    violated = bool(rul[tau] < k)
    win_hi = min(tau + k - 1, n - 1)
    s = shield_step(frame, design, tau + 1, win_hi)
    fail_in_win = end_idx is not None and tau < end_idx <= win_hi
    near_miss = s is not None and (end_idx is None or s < end_idx)
    vplus = bool(violated or near_miss)

    if design.mode == "teardown":
        return Observation(tau, violated, vplus, False, 1.0, float(violated), actions, False)
    if design.mode == "failures":
        return Observation(tau, violated, vplus, False, 1.0, 0.0, actions, False)
    if design.mode == "imputed":
        f = design.impute_feature
        guess = float(frame[f].iloc[tau]) if f in frame else np.inf
        return Observation(tau, violated, vplus, False, 1.0, float(guess < k), actions, False)

    p = design.propensity(frame, tau)
    if p_floor is not None:
        p = max(p, p_floor)
    audited = bool(rng.uniform() < p)
    exec_actions = actions
    abort = False
    if audited:
        stop = win_hi
        if s is not None and (end_idx is None or s < end_idx):
            stop, abort = s, True
        exec_actions = actions.copy()
        exec_actions[tau:stop] = "continue"
        exec_actions[stop] = "replace"
        if stop + 1 < n:
            exec_actions[stop + 1:] = "replace"
    if design.center is None:
        loss = vplus / p if audited else 0.0
    else:
        c = design.center
        loss = c + (vplus - c) / p if audited else c
    return Observation(tau, violated, vplus, audited, p, float(loss), exec_actions, abort)
