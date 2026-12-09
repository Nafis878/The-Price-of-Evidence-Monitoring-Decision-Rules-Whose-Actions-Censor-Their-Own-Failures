"""Track L experiments: certified lifecycle under drift, on real data (Tier R).

    python experiments/track_l.py --domain cmapss --seeds 5 --out results/track_l_cmapss.parquet

For every (shift scenario, proposer, monitor, seed) it runs the full lifecycle and stores one row of
metrics. The predictor (if a proposer needs one) is trained only on the scenario's proposal assets
plus the source's truncated test units of the pre-shift population, never on calibration or stream.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from phmbench.data.load import load                                    # noqa: E402
from phmbench.monitor import (AssumptionCTM, BernoulliCUSUM, ClaimDetector, Never, RiskCTM,  # noqa: E402
                              TwoChannel, WindowTest)
from phmbench.predict import GBMQuantile                               # noqa: E402
from phmbench.propose import age_grid, quantile_threshold              # noqa: E402
from phmbench.run.lifecycle import make_scenario, run_lifecycle        # noqa: E402
from phmbench.specs import safety_spec                                 # noqa: E402

DOMAINS = {
    "cmapss": dict(
        fleet=lambda: load("cmapss"),
        pre={"subset": "FD001", "split": "train"},
        shifts={"none": None, "fault-mode (FD003)": {"subset": "FD003", "split": "train"},
                "conditions (FD002)": {"subset": "FD002", "split": "train"},
                "both (FD004)": {"subset": "FD004", "split": "train"}},
        extra_train={"subset": "FD001", "split": "test"},
        k=10, cap=125.0, risk_at=60, describe="turbofan engine (NASA C-MAPSS simulation)", sizes=dict(n_proposal=30, n_calibration=40, n_pre=30, n_post=100, arrival=5, m=20, n_recal=30)),
    # N-CMAPSS: 99 run-to-failure units (DS08d excluded: corrupt at source), one step per flight,
    # lives 48-100 flights. Small fleet, so n_calibration = 25 (>= min_assets(0.1, 0.1) = 22) and
    # time constants scaled to the shorter lives (k, m, arrival). Two shift families, one domain each.
    "ncmapss": dict(
        fleet=lambda: load("ncmapss"),
        pre={"subset": ["DS01", "DS03", "DS04", "DS05", "DS06", "DS07"]},          # 65 units, mean life 81
        shifts={"none": None,
                "all-component faults (DS08)": {"subset": ["DS08a", "DS08c"]},     # 25 units, mean life 62
                "HPT+LPT, other route (DS02)": {"subset": "DS02"}},                 # 9 units, mean life 72
        k=5, cap=100.0, risk_at=30, describe="turbofan engine (NASA N-CMAPSS, real flight profiles)",
        sizes=dict(n_proposal=20, n_calibration=25, n_pre=20, n_post=60, arrival=2, m=10, n_recal=20)),
    # Severson et al. 2019 LFP cells: 124 cells, one step per cycle, lives 148-2237 cycles. Pre = batches
    # 2017-05-12 + 2018-04-12 (81 cells, mean life ~950); shift = batch 2017-06-30 (43 cells, ~470): a
    # harmful shift to shorter lives. Time constants scaled to ~5x longer lives than C-MAPSS.
    "severson": dict(
        fleet=lambda: load("severson"),
        pre={"subset": ["batch_2017-05-12", "batch_2018-04-12"]},
        shifts={"none": None, "shorter-life batch (2017-06-30)": {"subset": "batch_2017-06-30"}},
        k=50, cap=1200.0, risk_at=150, describe="LFP/graphite fast-charging battery cell (Severson et al. 2019)",
        sizes=dict(n_proposal=25, n_calibration=30, n_pre=25, n_post=60, arrival=25, m=100, n_recal=25)),
    "ncmapss-fc": dict(
        fleet=lambda: load("ncmapss"),
        pre={"meta.Fc": [1, 2]},                                                   # 60 units, short/medium flights
        shifts={"none": None, "long flights (Fc 3)": {"meta.Fc": 3}},              # 39 units, mean life 70
        k=5, cap=100.0, risk_at=30, describe="turbofan engine (NASA N-CMAPSS, real flight profiles)",
        sizes=dict(n_proposal=20, n_calibration=25, n_pre=20, n_post=60, arrival=2, m=10, n_recal=20)),
}


def monitors(eps, alpha):
    return {
        "never": lambda c, s: Never(),
        "window": lambda c, s: WindowTest(eps, alpha, 30),
        "cusum": lambda c, s: BernoulliCUSUM(eps, 3.0, 3.0),
        "claim": lambda c, s: ClaimDetector(eps, alpha, 1000),
        "assumption": lambda c, s: AssumptionCTM(s, alpha),
        "two-channel": lambda c, s: TwoChannel(eps, s, alpha),
        # risk-directed channel at age risk_at (needs the predictor's p.q10, so it is also used for age rules)
        "risk": lambda c, s, r: RiskCTM(r, alpha),
        "three-channel": lambda c, s, r: TwoChannel(eps, s, alpha, risk_values=r),
    }


RISK_MONITORS = {"risk", "three-channel"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="cmapss", choices=sorted(DOMAINS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--proposers", default="age,cbm-q10", help="comma list from: age, cbm-q10, llm")
    ap.add_argument("--monitors", default="never,window,cusum,claim,assumption,two-channel,risk,three-channel")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--llm-url", default="", help="OpenAI-compatible endpoint instead of a local model")
    args = ap.parse_args()
    cfg = DOMAINS[args.domain]
    out = args.out or Path("results") / f"track_l_{args.domain}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)

    fleet = cfg["fleet"]()
    want_p, want_m = args.proposers.split(","), args.monitors.split(",")
    llm = None
    if "llm" in want_p:
        from phmbench.propose.llm import LLMProposer, hf_generator, openai_compatible_generator
        gen = (openai_compatible_generator(args.llm_url, args.llm_model) if args.llm_url
               else hf_generator(args.llm_model))
    spec = safety_spec(cfg["k"])
    rows = []
    t0 = time.time()
    for seed, (shift, post) in itertools.product(range(args.seeds), cfg["shifts"].items()):
        sc = make_scenario(fleet, f"{args.domain}/{shift}/s{seed}", pre=cfg["pre"], post=post, seed=seed, **cfg["sizes"])
        extra_ids = []
        if cfg.get("extra_train"):                    # e.g. truncated test units of the pre-shift population
            extra = fleet.assets
            for k_, v in cfg["extra_train"].items():
                extra = extra[extra[k_] == v]
            extra_ids = list(extra["asset_id"])
        assert not set(extra_ids) & (set(sc.calibration_ids) | set(sc.stream_ids)), "predictor would see eval assets"
        pred = GBMQuantile(cap=cfg["cap"], seed=seed).fit(fleet, extra_ids + list(sc.proposal_ids))
        for pname, mname in itertools.product(want_p, want_m):
            history: list = []
            if pname == "age":
                proposer = age_grid()
            elif pname == "cbm-q10":
                proposer = quantile_threshold("p.q10")
            else:
                proposer = LLMProposer(gen, k=8, domain=cfg.get("describe", args.domain), eps=args.eps,
                                       memory=lambda h=history: h, include=quantile_threshold("p.q10", n=10))
            mon = monitors(args.eps, args.alpha)[mname]
            risky = mname in RISK_MONITORS
            r = run_lifecycle(fleet, sc, spec, proposer, mon, args.eps, args.delta,
                              predictor=pred if (pname != "age" or risky) else None, history=history,
                              risk_at=cfg["risk_at"] if risky else None)
            m = r.metrics()
            if pname == "llm":
                m["llm_invalid"] = sum(x["invalid"] for x in proposer.log)
                m["rules"] = " || ".join(c["rule_text"].replace(chr(10), " | ") for c in r.certificates)
            rows.append({"domain": args.domain, "shift": shift, "seed": seed, "proposer": pname, "monitor": mname,
                         "scenario_hash": sc.hash, "first_rule": r.certificates[0]["rule_text"].splitlines()[0]
                         if r.certificates else "", **m})
        print(f"[{time.time() - t0:6.0f}s] seed {seed} shift {shift}: done", flush=True)
        pd.DataFrame(rows).to_parquet(out, index=False)
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    (out.with_suffix(".json")).write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "spec": spec.text, "sizes": cfg["sizes"]}, indent=1))
    keys = ["cost_per_cycle", "violation_rate", "covered_violation_rate", "silent_exposure", "false_revocations",
            "revocation_delay_assets", "certified_share"]
    print(df.groupby(["shift", "proposer", "monitor"])[keys].mean().round(4).to_string())


if __name__ == "__main__":
    main()
