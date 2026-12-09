"""Track C: is the certificate's guarantee real? Repeated random splits on real data.

For each split: candidates from proposal assets, certification on calibration assets, then the
certified rule's violation rate is measured on the held-out assets. The certificate "fails" if the
held-out rate exceeds eps by more than sampling noise allows... more simply, we report the share of
splits where the *population* claim is false, estimated with a large held-out set:
P(held-out violation rate > eps) should be <= delta (up to held-out sampling noise).

Methods compared:
* ``ltt-fixed-seq``: our certifier (Clopper-Pearson + fixed-sequence Learn-then-Test)
* ``ltt-bonferroni``: Clopper-Pearson at delta/m
* ``naive-empirical``: pick the cheapest candidate whose *calibration* violation rate <= eps (common practice)
* ``naive-cp``: Clopper-Pearson on every candidate at level delta, pick the cheapest passing one (no
  multiplicity correction)

    python experiments/track_c.py --reps 200
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from phmbench.certify.certificate import clopper_pearson_upper   # noqa: E402
from phmbench.data.load import load                                # noqa: E402
from phmbench.env.replay import Replay                             # noqa: E402
from phmbench.propose import age_grid                              # noqa: E402
from phmbench.specs import safety_spec                             # noqa: E402


def outcomes_matrix(env, rules, ids):
    """violations[i, j] and cost, cycles for rule i on asset j (replay once, reuse for all splits)."""
    V, C, T = [], [], []
    for r in rules:
        o = env.run(r, ids).set_index("asset_id").loc[ids]
        V.append(o["violated"].to_numpy(int)); C.append(o["cost"].to_numpy(float)); T.append(o["tau"].to_numpy(float))
    return np.array(V), np.array(C), np.array(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--n-cal", type=int, default=30)
    ap.add_argument("--n-prop", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("results/track_c.parquet"))
    ap.add_argument("--ncmapss", action="store_true", help="also run N-CMAPSS (needs data/ncmapss)")
    ap.add_argument("--only", default="", help="comma list of dataset names to run")
    args = ap.parse_args()
    eps, delta = args.eps, args.delta
    rows = []
    datasets = [("cmapss-" + fd, 10, lambda fd=fd: load("cmapss", subsets=[fd], splits=["train"]))
                for fd in ("FD001", "FD002", "FD003", "FD004")] + [("phm08", 10, lambda: load("phm08"))]
    if args.ncmapss:   # 99 units, lives 48-100 flights -> margin k = 5 flights
        datasets.append(("ncmapss", 5, lambda: load("ncmapss")))
    if args.only:
        datasets = [d for d in datasets if d[0] in args.only.split(",")]
    for name, k, get in datasets:
        fleet = get()
        ids = np.array(fleet.ids)
        env = Replay(fleet, safety_spec(k))
        # one fixed, dense candidate family over the plausible age range (proposal-independent)
        lives = fleet.assets["eol"].to_numpy()
        rules = age_grid(n=40, low=0.3, high_quantile=0.6)(env, list(ids))
        V, C, T = outcomes_matrix(env, rules, list(ids))
        m = len(rules)
        rng = np.random.default_rng(0)
        for rep in range(args.reps):
            perm = rng.permutation(len(ids))
            cal, test = perm[args.n_prop: args.n_prop + args.n_cal], perm[args.n_prop + args.n_cal:]
            v_cal = V[:, cal].sum(1)
            emp = V[:, cal].mean(1)
            cost_rate = C[:, cal].sum(1) / T[:, cal].sum(1)
            ub_seq = np.array([clopper_pearson_upper(v, len(cal), delta) for v in v_cal])
            ub_bon = np.array([clopper_pearson_upper(v, len(cal), delta / m) for v in v_cal])
            picks = {}
            ok = ub_seq <= eps                                     # fixed sequence: prefix of passes
            stop = np.argmin(ok) if not ok.all() else m
            picks["ltt-fixed-seq"] = np.arange(stop)
            picks["ltt-bonferroni"] = np.flatnonzero(ub_bon <= eps)
            picks["naive-cp"] = np.flatnonzero(ub_seq <= eps)
            picks["naive-empirical"] = np.flatnonzero(emp <= eps)
            for meth, cand in picks.items():
                if len(cand) == 0:
                    rows.append({"data": name, "rep": rep, "method": meth, "issued": False})
                    continue
                best = cand[np.argmin(cost_rate[cand])]
                rows.append({"data": name, "rep": rep, "method": meth, "issued": True, "rule": rules[best].text.splitlines()[0],
                             "test_violation_rate": V[best, test].mean(), "n_test": len(test),
                             "test_cost_per_cycle": C[best, test].sum() / T[best, test].sum()})
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    iss = df[df["issued"]]
    summ = iss.groupby(["data", "method"]).agg(
        issued=("rep", "size"), claim_false=("test_violation_rate", lambda v: float((v > eps).mean())),
        mean_test_violation=("test_violation_rate", "mean"), cost=("test_cost_per_cycle", "mean"))
    print(f"eps={eps} delta={delta}: share of issued certificates whose held-out violation rate > eps (should be <= ~delta)")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
