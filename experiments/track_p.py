"""Track P: the preventive censoring paradox on real data (teardown-free certificates).

    python experiments/track_p.py --domain cmapss --seeds 5

Same lifecycle as Track L, but the monitor does not get teardown labels. Observation modes:
* ``teardown``  oracle (the true margin at every replacement is revealed), the Track L setting
* ``failures``  only in-service failures are seen (what a fleet without teardown knows)
* ``imputed``   the predictor's median RUL at replacement is used as the label
* ``ipcw-p``    randomized audit delays with propensity p, emergency shield, near-miss counted
* ``ipcw-strat`` audits concentrated on borderline units (predicted margin close to k)
Margins are wider than in Track L (C-MAPSS k = 20, N-CMAPSS k = 10): that is the regime where
violations are hidden late replacements rather than visible failures (D17).
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from track_l import DOMAINS                                            # noqa: E402
from phmbench.censor import AuditDesign, EnvelopeShield                                # noqa: E402
from phmbench.monitor import BettingClaimDetector, ClaimDetector, TwoChannel                 # noqa: E402
from phmbench.predict import GBMQuantile                               # noqa: E402
from phmbench.propose import age_grid, quantile_threshold              # noqa: E402
from phmbench.run.lifecycle import make_scenario, run_lifecycle        # noqa: E402
from phmbench.specs import safety_spec                                 # noqa: E402

MARGIN = {"cmapss": 20, "ncmapss": 10, "ncmapss-fc": 10, "severson": 100}


def designs(k, eps=0.1):
    return {
        # centered IPCW (unaudited assets do not bleed the bettor's capital); betting monitors only
        "ipcw-c-0.1": AuditDesign(mode="ipcw", p=0.1, center=eps),
        "ipcw-c-0.3": AuditDesign(mode="ipcw", p=0.3, center=eps),
        "ipcw-c-strat": AuditDesign(mode="ipcw", p=0.05, p_border=0.5, border=(k / 2, 2 * k), center=eps),
        "teardown": AuditDesign(mode="teardown"),
        "failures": AuditDesign(mode="failures"),
        "imputed": AuditDesign(mode="imputed"),
        "ipcw-0.1": AuditDesign(mode="ipcw", p=0.1),
        "ipcw-0.3": AuditDesign(mode="ipcw", p=0.3),
        # audit borderline units (predicted lower quantile within [k/2, 2k] at the trigger) more often
        "ipcw-strat": AuditDesign(mode="ipcw", p=0.05, p_border=0.5, border=(k / 2, 2 * k)),
        # + predictor-free envelope shield (needs --env-shield): stays valid when the predictor is stale
        "ipcw-strat-env": AuditDesign(mode="ipcw", p=0.05, p_border=0.5, border=(k / 2, 2 * k),
                                      extra_shields=(("s.env", 0.5),)),
        "ipcw-0.3-env": AuditDesign(mode="ipcw", p=0.3, extra_shields=(("s.env", 0.5),)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="cmapss", choices=sorted(MARGIN))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0, help="run seeds seed_start .. seed_start+seeds-1")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--margin", type=int, default=None)
    ap.add_argument("--modes", default="teardown,failures,imputed,ipcw-0.1,ipcw-0.3,ipcw-strat")
    ap.add_argument("--monitors", default="claim,three-channel")
    ap.add_argument("--proposers", default="age,cbm-q10")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-post", type=int, default=None, help="override the post-shift stream length")
    ap.add_argument("--shifts", default=None, help="comma-separated shift names (default: all)")
    ap.add_argument("--explore-frac", type=float, default=1.0)
    ap.add_argument("--p-alarm", type=float, default=1.0, help="audit propensity while a verify monitor is alarmed")
    ap.add_argument("--no-explore-guard", dest="explore_guard", action="store_false",
                    help="disable the margin guard (q10 <= k) during exploration (default: on, D22)")
    ap.add_argument("--resume", action="store_true", help="keep finished (seed, shift) rows in --out")
    ap.add_argument("--env-shield", action="store_true", help="fit the predictor-free envelope shield")
    args = ap.parse_args()
    cfg = dict(DOMAINS[args.domain])
    if args.n_post:
        cfg["sizes"] = {**cfg["sizes"], "n_post": args.n_post}
    if args.shifts:
        cfg["shifts"] = {n: v for n, v in cfg["shifts"].items() if n in args.shifts.split(",")}
    k = args.margin or MARGIN[args.domain]
    out = args.out or Path("results") / f"track_p_{args.domain}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    fleet = cfg["fleet"]()
    spec = safety_spec(k)
    ds = {n: dataclasses.replace(d, explore_frac=args.explore_frac, p_alarm=args.p_alarm,
                                       explore_guard=float(k) if args.explore_guard else None) for n, d in designs(k, args.eps).items()
          if n in args.modes.split(",")}

    def monitor(mname, lm):
        return {"claim": lambda c, s, r=None: ClaimDetector(args.eps, args.alpha, 1000),
                "three-channel": lambda c, s, r: TwoChannel(args.eps, s, args.alpha, risk_values=r),
                "betting": lambda c, s, r=None: BettingClaimDetector(args.eps, args.alpha, loss_min=lm),
                "three-channel-b": lambda c, s, r: TwoChannel(args.eps, s, args.alpha, risk_values=r,
                                                              claim="betting", loss_min=lm),
                # verify-on-alarm: label-free alarms escalate audits instead of revoking
                "three-channel-v": lambda c, s, r: TwoChannel(args.eps, s, args.alpha, risk_values=r,
                                                              claim="betting", loss_min=lm, on_alarm="verify")}[mname]
    rows, t0 = [], time.time()
    done = set()
    if args.resume and out.exists():
        rows = pd.read_parquet(out).to_dict("records")
        done = {(r["seed"], r["shift"]) for r in rows}
    for seed, (shift, post) in itertools.product(range(args.seed_start, args.seed_start + args.seeds), cfg["shifts"].items()):
        if (seed, shift) in done:
            continue
        sc = make_scenario(fleet, f"{args.domain}/{shift}/s{seed}", pre=cfg["pre"], post=post, seed=seed, **cfg["sizes"])
        extra_ids = []
        if cfg.get("extra_train"):
            extra = fleet.assets
            for k_, v in cfg["extra_train"].items():
                extra = extra[extra[k_] == v]
            extra_ids = list(extra["asset_id"])
        assert not set(extra_ids) & (set(sc.calibration_ids) | set(sc.stream_ids)), "predictor would see eval assets"
        pred = GBMQuantile(cap=cfg["cap"], seed=seed).fit(fleet, extra_ids + list(sc.proposal_ids))
        shield = EnvelopeShield().fit(fleet, extra_ids + list(sc.proposal_ids)) if args.env_shield else None
        for pname, mname, (dname, design) in itertools.product(args.proposers.split(","), args.monitors.split(","),
                                                               ds.items()):
            if design.center is not None and mname in ("claim", "three-channel"):
                continue                       # the SR grid assumes losses >= 0
            proposer = age_grid() if pname == "age" else quantile_threshold("p.q10")
            r = run_lifecycle(fleet, sc, spec, proposer, monitor(mname, design.min_loss()), args.eps, args.delta, predictor=pred,
                              risk_at=cfg["risk_at"] if mname.startswith("three-channel") else None,
                              observation=design, margin=k, shield_model=shield)
            rows.append({"domain": args.domain, "margin": k, "shift": shift, "seed": seed, "proposer": pname,
                         "monitor": mname, "observation": dname, "scenario_hash": sc.hash, **r.metrics()})
        print(f"[{time.time() - t0:6.0f}s] seed {seed} shift {shift}: done", flush=True)
        pd.DataFrame(rows).to_parquet(out, index=False)
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    out.with_suffix(".json").write_text(json.dumps({"args": {a: str(v) for a, v in vars(args).items()},
                                                    "spec": spec.text, "sizes": cfg["sizes"]}, indent=1))
    keys = ["operational_violation_rate", "silent_exposure", "post_change_failures", "explored_failures",
            "revocation_delay_assets", "false_revocations", "certificates_issued", "cost_per_cycle"]
    print(df.groupby(["shift", "proposer", "monitor", "observation"])[keys].mean().round(3).to_string())


if __name__ == "__main__":
    main()
