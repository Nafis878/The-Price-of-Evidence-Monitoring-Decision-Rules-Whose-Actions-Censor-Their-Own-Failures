"""Late change: failures after the change vs the change time nu (pre-change mu0 < eps, post-change mu1).

    PYTHONPATH=. python experiments/late_change.py --reps 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phmbench.monitor import BettingClaimDetector, ClaimDetector  # noqa: E402

EPS, ALPHA = 0.1, 0.05
DET = {
    # ours (default, D28): 1/2 EWMA-GRAPA + 1/2 geometric lambda-mixture e-detector; anytime-valid
    "ours (anytime)": lambda p: (BettingClaimDetector(EPS, ALPHA, loss_min=EPS - EPS / p), True),
    # same, but with the SR grid's guarantee type (false alarm <= alpha within H = 10000 assets)
    "ours (horizon H)": lambda p: (BettingClaimDetector(EPS, ALPHA, loss_min=EPS - EPS / p, horizon=10000), True),
    "ablation: EWMA-GRAPA part only": lambda p: (BettingClaimDetector(EPS, ALPHA, loss_min=EPS - EPS / p,
                                                                      method="grapa", starts=False,
                                                                      half_lives=(20.0,)), True),
    "previous design (D25: GRAPA running+EWMA+starts)": lambda p: (BettingClaimDetector(EPS, ALPHA,
                                                                   loss_min=EPS - EPS / p, method="grapa"), True),
    "ablation: running GRAPA only": lambda p: (BettingClaimDetector(EPS, ALPHA, loss_min=EPS - EPS / p, method="grapa",
                                                                    starts=False, half_lives=(float("inf"),)), True),
    "Shiryaev-Roberts grid (plain IPCW, horizon H)": lambda p: (ClaimDetector(EPS, ALPHA, 10000), False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("results/late_change.csv"))
    ap.add_argument("--nus", default="0,100,500,2000,8000")
    ap.add_argument("--detectors", default=";".join(DET))
    a = ap.parse_args()
    rows, p, mu0, mu1 = [], 0.3, 0.05, 0.25
    for nu in [int(v) for v in a.nus.split(",")]:
        for name, make in [(n, DET[n]) for n in a.detectors.split(";")]:
            for r in range(a.reps):
                rng = np.random.default_rng([7, nu, r])   # common random numbers: same stream for every detector
                d, centered = make(p)
                fails, false_alarm, t = 0, False, 0
                while t < nu + 200000:
                    mu = mu0 if t < nu else mu1
                    v, au = rng.uniform() < mu, rng.uniform() < p
                    if t >= nu:
                        fails += int(au and v)
                    d.update_outcome(0, (EPS + (v - EPS) / p if au else EPS) if centered else (v / p if au else 0.0))
                    t += 1
                    if d.revoked:
                        false_alarm = t <= nu
                        break
                rows.append({"rep": r, "nu": nu, "detector": name, "failures_post": fails, "false_alarm": false_alarm,
                             "delay": t - nu, "detected": d.revoked})
        print("nu", nu, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby(["nu", "detector"]).agg(fail=("failures_post", "mean"), delay=("delay", "median"),
                                             fa=("false_alarm", "mean"), det=("detected", "mean")).round(3))


if __name__ == "__main__":
    main()
