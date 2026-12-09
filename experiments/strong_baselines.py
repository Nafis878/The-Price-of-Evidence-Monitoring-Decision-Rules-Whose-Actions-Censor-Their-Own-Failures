"""Stronger baselines (pre-registered as family F5, docs/PREREGISTRATION.md).

All detectors see the same centered IPCW loss L = eps + A (V - eps) / p (or, for the CUSUM family, the
audited outcomes themselves) on common random numbers, so every comparison is paired by replicate.

    PYTHONPATH=. python experiments/strong_baselines.py --setting change0 --mus 0.25 --reps 1000
    PYTHONPATH=. python experiments/strong_baselines.py --setting late --nus 2000 --reps 1000
    PYTHONPATH=. python experiments/strong_baselines.py --calibrate          # GLR / CUSUM thresholds

Detectors (eps = .1, alpha = .05):
* ours (anytime) / ours (horizon H)         BettingClaimDetector, centered loss
* SR e-detector, centered (horizon H)       Shiryaev-Roberts over a lambda grid on the *same* centered loss
* mixture e-process, centered (anytime)     uniform mixture over a lambda grid (Robbins' method of mixtures)
* ONS betting, centered (anytime)           Online Newton Step bettor (Cutkosky & Orabona 2018)
* GLR-CUSUM on audits (horizon H)           Bernoulli GLR over all start times in a 3000-audit window,
                                            threshold calibrated by Monte Carlo so P(alarm within H) <= alpha
* oracle CUSUM (knows mu1, horizon H)       Page's CUSUM with the true mu1, threshold calibrated the same way
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phmbench.monitor import BettingClaimDetector  # noqa: E402

EPS, ALPHA, H = 0.1, 0.05, 10_000
CAL = Path("results/sim/glr_thresholds.json")


class SRCentered:
    def __init__(self, p, grid=10):
        lmax = 1.0 / (EPS - (EPS - EPS / p))                     # 1 + lam (L - eps) > 0 for lam < p/eps
        self.lams = np.linspace(0, lmax, grid + 2)[1:-1]
        self.R, self.revoked = np.zeros(grid), False

    def update(self, L, a, v):
        self.R = (self.R + 1) * (1 + self.lams * (L - EPS))
        self.revoked = self.R.mean() >= H / ALPHA


class MixtureCentered:
    def __init__(self, p, grid=10):
        lmax = 1.0 / (EPS / p)
        self.lams = np.linspace(0, lmax, grid + 2)[1:-1]
        self.W, self.revoked = np.ones(grid), False

    def update(self, L, a, v):
        self.W = self.W * (1 + self.lams * (L - EPS))
        self.revoked = self.W.mean() >= 1 / ALPHA


class ONSCentered:
    """Online Newton Step bettor on the wealth log(1 + lam (L - eps)), lam in [0, cap / (eps / p)]."""

    def __init__(self, p, cap=0.5):
        self.lmax, self.lam, self.A, self.logW, self.revoked = cap / (EPS / p), 0.0, 1.0, 0.0, False
        self.c = 2.0 / (2.0 - np.log(3.0))

    def update(self, L, a, v):
        g = L - EPS
        self.logW += np.log1p(self.lam * g)
        z = g / (1 + self.lam * g)
        self.A += z * z
        self.lam = float(np.clip(self.lam + self.c * z / self.A, 0.0, self.lmax))
        self.revoked = self.logW >= np.log(1 / ALPHA)


class GLRAudits:
    """Bernoulli GLR-CUSUM on audited outcomes (the audited subsequence is iid given the rate)."""

    def __init__(self, h, W=3000, n_max=400_000):
        self.h, self.W, self.C, self.m, self.revoked = h, W, np.zeros(n_max + 1), 0, False
        self.stat = 0.0

    def update(self, L, a, v):
        if not a:
            return
        self.m += 1
        self.C[self.m] = self.C[self.m - 1] + v
        k = np.arange(max(0, self.m - self.W), self.m)
        n = self.m - k
        s = self.C[self.m] - self.C[k]
        mu = np.clip(s / n, 1e-12, 1 - 1e-12)
        llr = np.where(mu > EPS, n * (mu * np.log(mu / EPS) + (1 - mu) * np.log((1 - mu) / (1 - EPS))), 0.0)
        self.stat = float(llr.max())
        self.revoked = self.stat >= self.h


class SRPlain:
    def __init__(self, p):
        from phmbench.monitor import ClaimDetector
        self.d, self.p = ClaimDetector(EPS, ALPHA, H), p

    def update(self, L, a, v):
        self.d.update_outcome(0, v / self.p if a else 0.0)

    @property
    def revoked(self):
        return self.d.revoked


class OracleCUSUM:
    def __init__(self, h, mu1):
        self.h, self.s, self.revoked = h, 0.0, False
        self.up, self.dn = np.log(mu1 / EPS), np.log((1 - mu1) / (1 - EPS))

    def update(self, L, a, v):
        if a:
            self.s = max(0.0, self.s + (self.up if v else self.dn))
        self.revoked = self.s >= self.h


class Ours:
    """Wraps BettingClaimDetector; plain=True feeds the plain IPCW loss A V / p instead of the centered one."""

    def __init__(self, p, horizon=None, plain=False, **kw):
        self.plain, self.p = plain, p
        lm = 0.0 if plain else EPS - EPS / p
        self.d = BettingClaimDetector(EPS, ALPHA, loss_min=lm, horizon=horizon, **kw)

    def update(self, L, a, v):
        self.d.update_outcome(0, (v / self.p if a else 0.0) if self.plain else L)

    @property
    def revoked(self):
        return self.d.revoked


def thresholds():
    return {k: float(v) for k, v in json.loads(CAL.read_text()).items()} if CAL.exists() else {}


def make_all(p, mu1, th, late=False):
    out = {"ours (anytime)": Ours(p), "ours (horizon H)": Ours(p, H),
           "SR e-detector, centered (horizon H)": SRCentered(p),
           "mixture e-process, centered (anytime)": MixtureCentered(p),
           "ONS betting, centered (anytime)": ONSCentered(p),
           "plain IPCW betting (GRAPA, plain loss)": Ours(p, plain=True, method="grapa"),
           "Shiryaev-Roberts grid, plain IPCW (horizon H)": SRPlain(p),
           "aGRAPA plug-in (ablation)": Ours(p, method="agrapa"),
           "previous design D25 (ablation)": Ours(p, method="grapa"),
           "running GRAPA, Thm 8 (ablation)": Ours(p, method="grapa", starts=False, half_lives=(float("inf"),))}
    if late:
        out["EWMA-GRAPA part only (ablation)"] = Ours(p, method="grapa", starts=False, half_lives=(20.0,))
    if f"glr_p{p:g}" in th:
        out["GLR-CUSUM on audits (horizon H)"] = GLRAudits(th[f"glr_p{p:g}"])
    if f"cusum_p{p:g}_mu{mu1:g}" in th:
        out["oracle CUSUM (knows mu1, horizon H)"] = OracleCUSUM(th[f"cusum_p{p:g}_mu{mu1:g}"], mu1)
    return out


def simulate(rng, p, mu_of_t, nu, n_max, dets):
    """Run every detector on one shared stream; returns per-detector (failures after nu, stop time)."""
    res, live, fails, t = {}, dict(dets), 0, 0
    while live and t < n_max:
        mu = mu_of_t(t)
        v, a = rng.uniform() < mu, rng.uniform() < p
        if t >= nu:
            fails += int(a and v)
        L = EPS + (v - EPS) / p if a else EPS
        t += 1
        for name in list(live):
            live[name].update(L, a, v)
            if live[name].revoked:
                res[name] = (fails, t)
                del live[name]
    for name in live:
        res[name] = (fails, None)
    return res


def calibrate(reps, out):
    """Monte Carlo thresholds: (1 - alpha) quantile of the max statistic over H assets under mu = eps."""
    th = {}
    for p in (0.1, 0.3):
        mx_glr, mx_cus = [], {mu: [] for mu in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5)}
        for r in range(reps):
            rng = np.random.default_rng([99, int(p * 1e4), r])
            g = GLRAudits(np.inf)
            cs = {mu: OracleCUSUM(np.inf, mu) for mu in mx_cus}
            best, bc = 0.0, {mu: 0.0 for mu in mx_cus}
            for _ in range(H):
                v, a = rng.uniform() < EPS, rng.uniform() < p
                g.update(0, a, v)
                best = max(best, g.stat)
                for mu, c in cs.items():
                    c.update(0, a, v)
                    bc[mu] = max(bc[mu], c.s)
            mx_glr.append(best)
            for mu in mx_cus:
                mx_cus[mu].append(bc[mu])
        th[f"glr_p{p:g}"] = float(np.quantile(mx_glr, 1 - ALPHA))
        for mu, xs in mx_cus.items():
            th[f"cusum_p{p:g}_mu{mu:g}"] = float(np.quantile(xs, 1 - ALPHA))
        print(p, {k: round(v, 3) for k, v in th.items()}, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(th, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=("change0", "late"), default="change0")
    ap.add_argument("--mus", default="0.15,0.2,0.25,0.3,0.4,0.5")
    ap.add_argument("--ps", default="0.1,0.3")
    ap.add_argument("--nus", default="0,100,500,2000,8000")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--cal-reps", type=int, default=2000)
    ap.add_argument("--cal-out", type=Path, default=CAL)
    a = ap.parse_args()
    if a.calibrate:
        calibrate(a.cal_reps, a.cal_out)
        return
    th, rows = thresholds(), []
    if a.setting == "change0":
        for mu in [float(x) for x in a.mus.split(",")]:
            for p in [float(x) for x in a.ps.split(",")]:
                for r in range(a.reps):
                    rng = np.random.default_rng([11, int(round(mu * 1e4)), int(round(p * 1e4)), r])
                    for name, (f, t) in simulate(rng, p, lambda t: mu, 0, 400_000, make_all(p, mu, th)).items():
                        rows.append({"setting": "change0", "mu1": mu, "p": p, "nu": 0, "rep": r, "detector": name,
                                     "failures": f, "assets": t, "detected": t is not None, "false_alarm": False})
                print(f"mu1 {mu} p {p} done", flush=True)
    else:
        p, mu0, mu1 = 0.3, 0.05, 0.25
        for nu in [int(x) for x in a.nus.split(",")]:
            for r in range(a.reps):
                rng = np.random.default_rng([13, nu, r])
                for name, (f, t) in simulate(rng, p, lambda t: mu0 if t < nu else mu1, nu, nu + 400_000,
                                             make_all(p, mu1, th, late=True)).items():
                    rows.append({"setting": "late", "mu1": mu1, "p": p, "nu": nu, "rep": r, "detector": name,
                                 "failures": f, "assets": t, "detected": t is not None,
                                 "false_alarm": t is not None and t <= nu})
            print(f"nu {nu} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby(["mu1", "p", "nu", "detector"]).agg(fail=("failures", "mean"), det=("detected", "mean"),
                                                        fa=("false_alarm", "mean")).round(3))


if __name__ == "__main__":
    main()
