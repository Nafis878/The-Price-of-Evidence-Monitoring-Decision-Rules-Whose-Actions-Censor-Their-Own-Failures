"""Monitors decide, from a deployment stream, when a certificate must be revoked.

Two kinds of evidence arrive over time (see ``phmbench.run.stream``):

* ``entry(asset_id, signature)``: an asset has completed its first m life steps; ``signature`` is a
  vector summarising those steps (operating profile and early observations). Cheap and early.
* ``outcome(asset_id, violated)``: an asset's episode ended (replacement or failure), revealing
  whether it violated the spec. Exact, but it arrives only after a whole asset life.

Every monitor exposes ``update_entry``, ``update_outcome`` and ``revoked`` / ``reason``.

Reference monitors (anytime-valid: checking after every event does not inflate false alarms):

* ``ClaimDetector``  Shiryaev-Roberts e-detector for "violation probability rose above eps": with
  threshold H/α, P(false revocation within H outcomes) <= α, and the detection delay does not grow
  with how long the certificate was valid before the change. Default claim channel.
* ``ClaimEProcess``  tests H0 "violation probability <= eps" by betting (Waudby-Smith & Ramdas):
  capital spread over bets λ in [0, 1/eps), each multiplied by (1 + λ (V_i - eps)), with jumper
  mixing so a long good run cannot bankrupt it. Under H0 a non-negative supermartingale, so by
  Ville's inequality P(ever revoke) <= α. Revokes only when
  the *certified claim itself* is contradicted, so harmless drift never triggers it.
* ``AssumptionCTM``  conformal test martingale (Vovk) on entry signatures: tests exchangeability of
  new assets with the calibration assets, the assumption the certificate rests on. Scores are
  Mahalanobis distances (Ledoit-Wolf covariance) fitted on half of the calibration signatures; the
  other half seeds the conformal bag. Betting: Simple Jumper. Fast, but also fires on harmless drift.
* ``TwoChannel``     ClaimDetector + AssumptionCTM; revokes when either fires; α is split between them.

Baselines: ``Never``, ``Periodic`` (re-certify every N outcomes), ``WindowTest`` (repeated
binomial test on the last W outcomes: not anytime-valid) and ``BernoulliCUSUM``.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom
from sklearn.covariance import LedoitWolf


class Monitor:
    name = "monitor"

    def __init__(self):
        self.revoked, self.reason, self.n_entries, self.n_outcomes = False, "", 0, 0
        self.trace: list[tuple[str, int, float]] = []          # (channel, event index, statistic)

    def update_entry(self, asset_id, signature):
        self.n_entries += 1

    def update_outcome(self, asset_id, violated: bool):
        self.n_outcomes += 1

    def update_risk(self, asset_id, value):
        """Risk-feature evidence at the age checkpoint (None if the asset was not in service then)."""

    def _revoke(self, reason):
        if not self.revoked:
            self.revoked, self.reason = True, reason


class Never(Monitor):
    name = "never"


class Periodic(Monitor):
    name = "periodic"

    def __init__(self, every: int = 50):
        super().__init__()
        self.every = every

    def update_outcome(self, asset_id, violated):
        super().update_outcome(asset_id, violated)
        if self.n_outcomes >= self.every:
            self._revoke(f"scheduled re-certification after {self.every} outcomes")


class WindowTest(Monitor):
    """Revoke if the last W outcomes reject H0: p <= eps at level α (binomial test, repeated)."""
    name = "window"

    def __init__(self, eps: float, alpha: float = 0.05, window: int = 30):
        super().__init__()
        self.eps, self.alpha, self.window, self.buf = eps, alpha, window, []

    def update_outcome(self, asset_id, violated):
        super().update_outcome(asset_id, violated)
        self.buf = (self.buf + [int(violated)])[-self.window:]
        pval = binom.sf(sum(self.buf) - 1, len(self.buf), self.eps)
        self.trace.append(("claim", self.n_outcomes, pval))
        if pval <= self.alpha:
            self._revoke(f"window test p={pval:.3g} on last {len(self.buf)} outcomes")


class BernoulliCUSUM(Monitor):
    """CUSUM for a rise of the violation rate from eps to rho*eps."""
    name = "cusum"

    def __init__(self, eps: float, rho: float = 3.0, h: float = 3.0):
        super().__init__()
        p0, p1 = eps, min(0.99, rho * eps)
        self.llr1, self.llr0 = np.log(p1 / p0), np.log((1 - p1) / (1 - p0))
        self.h, self.s = h, 0.0

    def update_outcome(self, asset_id, violated):
        super().update_outcome(asset_id, violated)
        self.s = max(0.0, self.s + (self.llr1 if violated else self.llr0))
        self.trace.append(("claim", self.n_outcomes, self.s))
        if self.s >= self.h:
            self._revoke(f"CUSUM statistic {self.s:.2f} >= {self.h}")


class ClaimEProcess(Monitor):
    """Betting test of H0: violation probability <= eps, with Vovk-style "jumper" capital mixing.

    Capital is spread over bets λ in {0, ..., <1/eps}; λ = 0 never bets. Each step a fraction
    ``jump`` of total capital is redistributed evenly before betting. Redistribution moves capital
    and each bet has non-positive expected gain under H0, so the total is a non-negative
    supermartingale under H0 and Ville's inequality gives P(ever revoke | H0) <= alpha. Because the
    λ = 0 share is never lost, a long run of good outcomes cannot bankrupt the test, so a later rise
    in the violation rate is still detected quickly. ``jump=0`` gives the plain mixture e-process.
    """
    name = "claim-eprocess"

    def __init__(self, eps: float, alpha: float = 0.05, grid: int = 10, jump: float = 0.02):
        super().__init__()
        self.eps, self.alpha, self.jump = eps, alpha, jump
        self.lams = np.linspace(0.0, 1.0, grid + 1)[:-1] / eps          # 0, ..., strictly below 1/eps
        self.cap = np.full(len(self.lams), 1.0 / len(self.lams))

    @property
    def e_value(self) -> float:
        return float(self.cap.sum())

    def update_outcome(self, asset_id, violated):
        super().update_outcome(asset_id, violated)
        total = self.cap.sum()
        self.cap = (1 - self.jump) * self.cap + self.jump * total / len(self.cap)
        self.cap = self.cap * (1 + self.lams * (float(violated) - self.eps))
        e = self.e_value
        self.trace.append(("claim", self.n_outcomes, e))
        if e >= 1 / self.alpha:
            self._revoke(f"claim e-value {e:.1f} >= 1/alpha={1 / self.alpha:.0f}: violation rate exceeds eps")


class ClaimDetector(Monitor):
    """Shiryaev-Roberts e-detector for a rise of the violation rate above eps (horizon-H guarantee).

    For each bet λ in a grid on (0, 1/eps), R_λ <- (R_λ + 1) (1 + λ (V - eps)), i.e. the sum over all
    start times j of the betting martingale started at j. The statistic is the mean over λ. Under H0
    (every outcome has violation probability <= eps), the sum over the first H start times is a
    non-negative supermartingale with initial value H, so by Ville's inequality
    P(revocation within H outcomes | H0) <= alpha with threshold H/alpha. After a change to rate p,
    the delay is about log(H G / alpha) / KL(p || eps), independent of when the change happens.
    """
    name = "claim-detector"

    def __init__(self, eps: float, alpha: float = 0.05, horizon: int = 1000, grid: int = 10):
        super().__init__()
        self.eps, self.alpha, self.horizon = eps, alpha, horizon
        self.lams = np.linspace(0.0, 1.0, grid + 2)[1:-1] / eps
        self.R = np.zeros(len(self.lams))
        self.threshold = horizon / alpha

    @property
    def statistic(self) -> float:
        return float(self.R.mean())

    def update_outcome(self, asset_id, violated):
        super().update_outcome(asset_id, violated)
        self.R = (self.R + 1) * (1 + self.lams * (float(violated) - self.eps))
        s = self.statistic
        self.trace.append(("claim", self.n_outcomes, s))
        if s >= self.threshold:
            self._revoke(f"claim detector {s:.0f} >= H/alpha={self.threshold:.0f}: violation rate exceeds eps")


def _start_norm(n_max: int = 10**6) -> float:
    """1 / sum_{n>=2} 1/(n log^2 n): partial sum plus the integral tail 1/log(n_max)."""
    n = np.arange(2, n_max + 1, dtype=float)
    return 1.0 / (float(np.sum(1.0 / (n * np.log(n) ** 2))) + 1.0 / np.log(n_max))


_START_NORM = _start_norm()


class BettingClaimDetector(Monitor):
    """Anytime-valid claim test started at certificate issuance: M_t = prod (1 + lam_t (L_t - eps)) with a
    *predictable* bet lam_t (aGRAPA-style plug-in from an exponentially weighted mean/variance of past
    losses, 0 while the estimate is <= eps, capped at ``cap``/eps). Any non-negative loss with mean <= eps
    under H0 (incl. IPCW losses in [0, 1/p]) makes M a non-negative supermartingale, so
    P(ever revoke | H0) <= alpha with threshold 1/alpha: no horizon, and quiet periods cost nothing
    because the bet is 0 while the running estimate is below eps (unlike a fixed bet grid)."""
    name = "betting-claim"

    def __init__(self, eps: float, alpha: float = 0.05, half_life: float = 20.0, cap: float = 0.5,
                 loss_min: float = 0.0, method: str = "hybrid", half_lives: tuple = (20.0, float("inf")),
                 starts: bool = True, horizon: int | None = None, grid: int = 20):
        super().__init__()
        # bets stay non-negative for losses >= loss_min (0 for 0/1 or plain IPCW; < 0 for centered IPCW)
        self.eps, self.alpha, self.lam_max = eps, alpha, cap / (eps - loss_min)
        self.method = method
        self.threshold = 1.0 / alpha
        self.M = 1.0
        if method == "agrapa":            # second-order plug-in (ablation; growth rate < KL, D25)
            self.w = 0.5 ** (1.0 / half_life)
            self.m, self.v = eps, eps * (1 - eps)
        elif method == "hybrid":
            # D28 (default): M = 1/2 * EWMA-GRAPA wealth + 1/2 * lambda-mixture e-detector.
            # * EWMA-GRAPA bets ~0 in quiet periods, so its wealth survives them and it re-adapts fast after
            #   a change (strong for early/moderate changes).
            # * the e-detector S = mean_k sum_j w_j prod_{i>=j} (1 + lam_k x_i) + unused weight, over a
            #   geometric grid lam_k = geomspace(.02, .5) / (eps - loss_min): Bayes-mixture regret (no
            #   plug-in lag) and a change at nu costs only log(1/w_nu) ~ log nu + 2 log log nu nats.
            # Each part is a test supermartingale with initial value 1 under H0, so their average is too
            # (Ville: P(ever revoke | H0) <= alpha); the average costs at most log 2 nats vs either part.
            unit = 1.0 / (eps - loss_min)
            self.lams = unit * np.geomspace(0.02, 0.5, grid)
            self.decay = [1.0 - 0.5 ** (1.0 / half_life)]
            self.hist, self.W = [dict()], [1.0]
            self.horizon = horizon
            self._S, self._used, self._t, self._c = np.zeros(grid), 0.0, 0, _START_NORM
        elif method == "grapa":
            # exact growth-rate-optimal plug-in: lam_t = argmax_lam sum_j w_j log(1 + lam x_j) over past
            # increments x_j = L_j - eps (predictable). One component per half-life; the monitored wealth
            # is their average, itself a test martingale (costs <= log(#components) nats).
            self.decay = [0.0 if np.isinf(h) else 1.0 - 0.5 ** (1.0 / h) for h in half_lives]
            self.hist = [dict() for _ in half_lives]       # increment value -> weight
            self.W = [1.0 for _ in half_lives]
            # optional change-detection component (e-detector): S_t = sum_{j<=t} w_j prod_{j<=i<=t}(1+lam_i x_i)
            # + sum_{j>t} w_j, with sum_j w_j = 1 and w_j ~ 1/(j log^2 j): a test supermartingale with no
            # horizon; a change at nu costs only ~log(nu) + 2 log log(nu) extra nats (D25).
            self.starts, self.horizon = starts, horizon
            if starts:
                self._A, self._used, self._t = 0.0, 0.0, 0
                self._c = _START_NORM
        else:
            raise ValueError(method)

    def _start_weight(self, t: int) -> float:
        if self.horizon is not None:              # horizon-H guarantee (as the SR grid): uniform starts
            return 1.0 / self.horizon if t <= self.horizon else 0.0
        return self._c / ((t + 1) * np.log(t + 1) ** 2)

    @property
    def statistic(self) -> float:
        return self.M

    def _grapa_lam(self, hist: dict) -> float:
        if not hist:
            return 0.0
        x = np.fromiter(hist.keys(), float)
        w = np.fromiter(hist.values(), float)

        def g(lam):                                   # derivative of the weighted log-wealth, decreasing
            return float(np.sum(w * x / (1.0 + lam * x)))
        if g(0.0) <= 0:
            return 0.0
        if g(self.lam_max) >= 0:
            return self.lam_max
        # safeguarded Newton on the concave log-wealth: keep a bracket [lo, hi] with g(lo) > 0 > g(hi)
        lo, hi = 0.0, self.lam_max
        lam = 0.5 * hi
        for _ in range(30):
            d = 1.0 + lam * x
            gv = float(np.sum(w * x / d))
            if gv > 0:
                lo = lam
            else:
                hi = lam
            if hi - lo < 1e-7 * self.lam_max:
                break
            step = lam + gv / float(np.sum(w * x * x / (d * d)))
            if abs(step - lam) < 1e-9 * self.lam_max:
                break
            lam = step if lo < step < hi else 0.5 * (lo + hi)
        return lam

    def update_outcome(self, asset_id, violated):
        super().update_outcome(asset_id, violated)
        L = float(violated)
        x = L - self.eps
        if self.method == "agrapa":
            d = self.m - self.eps
            lam = 0.0 if d <= 0 else min(self.lam_max, d / (self.v + d * d))
            self.M *= 1.0 + lam * x
            self.m = self.w * self.m + (1 - self.w) * L
            self.v = self.w * self.v + (1 - self.w) * (L - self.m) ** 2
        elif self.method == "hybrid":
            hist, dec = self.hist[0], self.decay[0]
            lam = self._grapa_lam(hist)                       # predictable
            self.W[0] *= 1.0 + lam * x
            for key in hist:
                hist[key] *= 1.0 - dec
            key = round(x, 9)
            hist[key] = hist.get(key, 0.0) + dec
            self._t += 1
            w = self._start_weight(self._t)
            self._S = (self._S + w) * (1.0 + self.lams * x)
            self._used += w
            self.M = 0.5 * self.W[0] + 0.5 * float((self._S + max(0.0, 1.0 - self._used)).mean())
        else:
            lam_track = None
            for c, (hist, dec) in enumerate(zip(self.hist, self.decay)):
                lam = self._grapa_lam(hist)            # chosen before seeing x: predictable
                if dec and lam_track is None:
                    lam_track = lam
                self.W[c] *= 1.0 + lam * x
                if dec:
                    for key in hist:
                        hist[key] *= 1.0 - dec
                key = round(x, 9)
                hist[key] = hist.get(key, 0.0) + (dec if dec else 1.0)
            comps = list(self.W)
            if self.starts:
                self._t += 1
                w = self._start_weight(self._t)
                lam = lam_track if lam_track is not None else 0.0
                self._A = (self._A + w) * (1.0 + lam * x)       # new start at t, then everyone bets lam
                self._used += w
                comps.append(self._A + max(0.0, 1.0 - self._used))
            self.M = float(np.mean(comps))
        self.trace.append(("claim", self.n_outcomes, self.M))
        if self.M >= self.threshold:
            self._revoke(f"claim martingale {self.M:.1f} >= 1/alpha: violation rate exceeds eps")


class AssumptionCTM(Monitor):
    name = "assumption-ctm"

    def __init__(self, calib_signatures: np.ndarray, alpha: float = 0.05, jump: float = 0.01, seed: int = 0):
        super().__init__()
        X = np.asarray(calib_signatures, dtype=float)
        if len(X) < 6:
            raise ValueError("AssumptionCTM needs at least 6 calibration signatures")
        self.rng = np.random.default_rng(seed)
        idx = self.rng.permutation(len(X))
        fit, bag = X[idx[: len(X) // 2]], X[idx[len(X) // 2:]]
        self.mu, self.sd = fit.mean(0), fit.std(0) + 1e-9
        self.cov = LedoitWolf().fit((fit - self.mu) / self.sd)
        self.scores = list(self._score(bag))
        self.alpha, self.jump = alpha, jump
        self.eps_vals = np.array([-1.0, 0.0, 1.0])
        self.cap = np.full(3, 1 / 3)                                     # Simple Jumper capital per ε
        self.M = 1.0

    def _score(self, X):
        Z = (np.atleast_2d(X) - self.mu) / self.sd
        return self.cov.mahalanobis(np.nan_to_num(Z))

    def update_entry(self, asset_id, signature):
        super().update_entry(asset_id, signature)
        a = float(self._score(signature)[0])
        s = np.array(self.scores + [a])
        p = (np.sum(s > a) + self.rng.uniform() * np.sum(s == a)) / len(s)   # smoothed conformal p-value
        self.scores.append(a)
        total = self.cap.sum()                                            # Simple Jumper (Vovk et al.)
        self.cap = (1 - self.jump) * self.cap + self.jump * total / 3
        self.cap = self.cap * (1 + self.eps_vals * (p - 0.5))
        self.M = float(self.cap.sum())
        self.trace.append(("assumption", self.n_entries, self.M))
        if self.M >= 1 / self.alpha:
            self._revoke(f"exchangeability martingale {self.M:.1f} >= 1/alpha: new assets differ from calibration")


class RiskCTM(Monitor):
    """Risk-directed assumption channel: a conformal test martingale on a scalar *risk feature*
    (default: the predictor's lower RUL quantile) read at a fixed age checkpoint, for assets still in
    service then. Low values (shorter predicted life) are the anomalous direction, so harmless shifts
    that do not shorten predicted life produce no evidence. The bag is the calibration assets' values
    under the same rule and the same in-service filter, so under exchangeability the smoothed
    conformal p-values are i.i.d. uniform and P(revocation ever) <= alpha (Ville)."""
    name = "risk-ctm"

    def __init__(self, calib_values, alpha: float = 0.05, jump: float = 0.01, seed: int = 0):
        super().__init__()
        v = np.asarray([x for x in calib_values if x is not None and np.isfinite(x)], dtype=float)
        if len(v) < 5:
            raise ValueError("RiskCTM needs at least 5 calibration values")
        self.rng = np.random.default_rng(seed + 1)
        self.scores = list(-v)                                            # higher score = riskier
        self.alpha, self.jump = alpha, jump
        # one-sided Simple Jumper: only bets that p-values are small (assets riskier than calibration);
        # betting function 1 + e (p - 1/2) with e in {-1, 0}, so large p (safer assets) cannot add evidence
        self.eps_vals = np.array([-1.0, 0.0])
        self.cap = np.full(2, 1 / 2)
        self.M = 1.0
        self.n_risk = 0

    def update_risk(self, asset_id, value):
        if value is None or not np.isfinite(value):
            return                                                        # not in service at the checkpoint
        self.n_risk += 1
        a = -float(value)
        s = np.array(self.scores + [a])
        p = (np.sum(s > a) + self.rng.uniform() * np.sum(s == a)) / len(s)
        self.scores.append(a)
        total = self.cap.sum()
        self.cap = (1 - self.jump) * self.cap + self.jump * total / len(self.cap)
        self.cap = self.cap * (1 + self.eps_vals * (p - 0.5))
        self.M = float(self.cap.sum())
        self.trace.append(("risk", self.n_risk, self.M))
        if self.M >= 1 / self.alpha:
            self._revoke(f"risk martingale {self.M:.1f} >= 1/alpha: new assets look riskier than calibration")


class TwoChannel(Monitor):
    """Claim channel (outcomes) + assumption channel (early-life signatures). With ``risk_values``
    a third, risk-directed channel (RiskCTM) is added; alpha is split claim : rest = split : 1-split,
    and the rest equally between assumption and risk (union bound keeps the total <= alpha)."""
    name = "two-channel"

    def __init__(self, eps: float, calib_signatures, alpha: float = 0.05, split: float = 0.5, horizon: int = 1000,
                 seed: int = 0, risk_values=None, claim: str = "sr", loss_min: float = 0.0,
                 on_alarm: str = "revoke"):
        super().__init__()
        # on_alarm = "verify": a label-free alarm (assumption / risk) does not revoke; it sets
        # ``alarmed`` so the operator escalates audits, and only the claim channel revokes. Revocation
        # validity then rests on the claim channel alone, so it gets the whole alpha.
        if on_alarm not in ("revoke", "verify"):
            raise ValueError("on_alarm must be 'revoke' or 'verify'")
        self.on_alarm, self.alarmed, self.alarm_reason = on_alarm, False, None
        if on_alarm == "verify":
            split = 1.0
        # claim channel: "sr" = Shiryaev-Roberts grid (horizon-H guarantee), "betting" = adaptive
        # predictable-bet test martingale (anytime guarantee, faster; see BettingClaimDetector)
        self.claim = (BettingClaimDetector(eps, alpha * split, loss_min=loss_min) if claim == "betting"
                      else ClaimDetector(eps, alpha * split, horizon))
        rest = alpha * (1 - split) if on_alarm == "revoke" else alpha   # verify: alarms are not revocations
        # a rule that replaces almost every calibration asset before the risk checkpoint leaves no risk
        # bag (and its stream assets give no risk evidence either): drop the channel, keep alpha for the rest
        n_rv = 0 if risk_values is None else sum(1 for x in risk_values if x is not None and np.isfinite(x))
        self.risk = RiskCTM(risk_values, rest / 2, seed=seed) if n_rv >= 5 else None
        self.assume = AssumptionCTM(calib_signatures, rest / 2 if self.risk else rest, seed=seed)

    def update_risk(self, asset_id, value):
        if self.risk is None:
            return
        self.risk.update_risk(asset_id, value)
        if self.risk.revoked:
            self._alarm("risk: " + self.risk.reason)

    def update_entry(self, asset_id, signature):
        super().update_entry(asset_id, signature)
        self.assume.update_entry(asset_id, signature)
        if self.assume.revoked:
            self._alarm("assumption: " + self.assume.reason)

    def _alarm(self, reason):
        if self.on_alarm == "revoke":
            self._revoke(reason)
        elif not self.alarmed:
            self.alarmed, self.alarm_reason = True, reason

    def update_outcome(self, asset_id, violated):
        super().update_outcome(asset_id, violated)
        self.claim.update_outcome(asset_id, violated)
        if self.claim.revoked:
            self._revoke("claim: " + self.claim.reason)

    @property
    def trace(self):
        return self.claim.trace + self.assume.trace + (self.risk.trace if self.risk else [])

    @trace.setter
    def trace(self, v):
        pass
