"""Price of evidence (Theorems 7-8): audit-induced failures before detection vs the lower bound.

Post-change margins V ~ Bern(mu1); every asset is audited with probability p; an audited violator
fails (no shield, r = 0). For each detector we record failures and assets until revocation.

    python experiments/price_of_evidence.py --reps 300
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


def kl(a, b):
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def bound(mu, alpha=ALPHA):
    """Theorem 7 (r = 0, detectors that eventually revoke): mu * log(1/alpha) / KL(mu || eps)."""
    return mu * np.log(1 / alpha) / kl(mu, EPS)


class OracleSPRT:
    """Wald's one-sided SPRT that knows mu1: the best any detector can do (a test martingale, valid by Ville)."""

    def __init__(self, mu, alpha):
        self.mu, self.llr, self.t, self.revoked = mu, 0.0, np.log(1 / alpha), False

    def update_audit(self, a, v):
        if a:
            self.llr += np.log(self.mu / EPS) if v else np.log((1 - self.mu) / (1 - EPS))
        self.revoked = self.llr >= self.t


DETECTORS = {
    "centered betting (ours)": (lambda p, al, mu: BettingClaimDetector(EPS, al, loss_min=EPS - EPS / p), "centered"),
    "centered aGRAPA (ablation)": (lambda p, al, mu: BettingClaimDetector(EPS, al, loss_min=EPS - EPS / p,
                                                                           method="agrapa"), "centered"),
    "plain IPCW betting": (lambda p, al, mu: BettingClaimDetector(EPS, al, method="grapa"), "plain"),
    "Shiryaev-Roberts grid": (lambda p, al, mu: ClaimDetector(EPS, al, 1000), "plain"),
    "oracle SPRT (knows mu1)": (lambda p, al, mu: OracleSPRT(mu, al), "oracle"),
}


def run(make, kind, mu, p, reps, n_max, rng=None, alpha=ALPHA):
    """Common random numbers: replicate r of cell (mu, p, alpha) draws the same (V, A) stream for every
    detector, so detectors are compared on identical asset sequences (paired by replicate)."""
    out = []
    for r in range(reps):
        rng = np.random.default_rng([int(round(mu * 1e4)), int(round(p * 1e4)),
                                     int(round(-np.log10(alpha) * 1e3)), r])
        d, fails = make(p, alpha, mu), 0
        for t in range(n_max):
            v, a = rng.uniform() < mu, rng.uniform() < p
            fails += int(a and v)
            if kind == "oracle":
                d.update_audit(a, v)
            else:
                L = (EPS + (v - EPS) / p if a else EPS) if kind == "centered" else (v / p if a else 0.0)
                d.update_outcome(0, L)
            if d.revoked:
                out.append((r, fails, t + 1, True))
                break
        else:
            out.append((r, fails, n_max, False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--n-max", type=int, default=200_000)  # far beyond every detection time: no truncation
    ap.add_argument("--out", type=Path, default=Path("results/price_of_evidence.csv"))
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--mus", default="0.15,0.2,0.25,0.3,0.4,0.5", help="subset of mu1 values (for parallel shards)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--alpha-sweep", action="store_true", help="also run alpha in {1e-2,1e-3,1e-4,1e-6}")
    args = ap.parse_args()
    rows = []
    if args.plot_only:
        fa = args.out.with_name("price_of_evidence_alpha.csv")
        plot(pd.read_csv(args.out), args.out.with_suffix(".png"), pd.read_csv(fa) if fa.exists() else None)
        return
    if args.alpha_sweep:
        for al in (0.05, 1e-2, 1e-3, 1e-4, 1e-6):
            for mu in [float(m) for m in args.mus.split(",")]:
                for name in ("centered betting (ours)", "centered aGRAPA (ablation)", "oracle SPRT (knows mu1)"):
                    make, kind = DETECTORS[name]
                    for r, f, n, det in run(make, kind, mu, 0.3, args.reps, args.n_max, alpha=al):
                        rows.append({"rep": r, "alpha": al, "mu1": mu, "p": 0.3, "detector": name, "failures": f,
                                     "assets": n, "detected": det, "bound": bound(mu, al)})
            print(f"alpha = {al:g} done", flush=True)
        df = pd.DataFrame(rows)
        out = args.out.with_name(args.out.stem.replace("price_of_evidence", "price_of_evidence_alpha") + ".csv")
        df.to_csv(out, index=False)
        return
    for mu in [float(m) for m in args.mus.split(",")]:
        for p in (0.1, 0.3, 1.0):
            for name, (make, kind) in DETECTORS.items():
                if p == 1.0 and name not in ("centered betting (ours)", "oracle SPRT (knows mu1)"):
                    continue                       # at p = 1 the plain and centered losses coincide
                for r, f, n, det in run(make, kind, mu, p, args.reps, args.n_max):
                    rows.append({"rep": r, "mu1": mu, "p": p, "detector": name, "failures": f, "assets": n, "detected": det})
        print(f"mu1 = {mu} done", flush=True)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    if args.no_plot:
        return
    fa = args.out.with_name("price_of_evidence_alpha.csv")
    plot(df, args.out.with_suffix(".png"), pd.read_csv(fa) if fa.exists() else None)


def plot(df, path, dfa=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    s1, s2, s3 = "#2a78d6", "#eb6834", "#1baf7a"                      # categorical slots 1-3, fixed order
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    n = 4 if dfa is not None else 3
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.1), constrained_layout=True)
    ours = df[df.detector == "centered betting (ours)"]
    mus = np.linspace(0.13, 0.52, 100)
    pcol = {0.1: s1, 0.3: s2, 1.0: s3}

    def ref(ax):
        ax.plot(mus, bound(mus), color=muted, lw=1.5, ls="--", label="lower bound (Thm 7)")

    ax = axes[0]
    ref(ax)
    for p, g in ours.groupby("p"):
        m = g.groupby("mu1").failures.mean()
        ax.plot(m.index, m.values, color=pcol[p], lw=2, marker="o", ms=4, label=f"ours, p = {p:g}")
    ax.set(xlabel=r"post-change violation rate $\mu_1$ ($\varepsilon$ = 0.1)", ylabel="failures before revocation",
           title="(a) Failures do not depend on p")
    ax = axes[1]
    ref(ax)
    orc = df[(df.p == 0.3) & (df.detector == "oracle SPRT (knows mu1)")].groupby("mu1").failures.mean()
    ax.plot(orc.index, orc.values, color=muted, lw=1.5, ls=":", marker="s", ms=3, label=r"oracle SPRT (knows $\mu_1$)")
    for name, c in (("centered betting (ours)", s1), ("plain IPCW betting", s2), ("Shiryaev-Roberts grid", s3)):
        m = df[(df.p == 0.3) & (df.detector == name)].groupby("mu1").failures.mean()
        ax.plot(m.index, m.values, color=c, lw=2, marker="o", ms=4, label=name)
    ax.set(xlabel=r"post-change violation rate $\mu_1$", ylabel="failures before revocation",
           title="(b) Detectors at p = 0.3")
    ax = axes[2]
    for p, g in ours.groupby("p"):
        m = g.groupby("mu1").assets.median()
        ax.plot(m.index, m.values, color=pcol[p], lw=2, marker="o", ms=4, label=f"p = {p:g}")
    ax.set(xlabel=r"post-change violation rate $\mu_1$", ylabel="assets until revocation (median)",
           title="(c) Delay scales like 1/p")
    for ax in axes[:3]:
        ax.set_yscale("log")
    if dfa is not None:
        ax = axes[3]
        a = dfa[dfa.mu1 == 0.25]
        ax.axhline(1.0, color=muted, lw=1.5, ls="--", label="lower bound (Thm 7)")
        for name, c, ls, lab in (("oracle SPRT (knows mu1)", muted, ":", "oracle SPRT"),
                                 ("centered betting (ours)", s1, "-", "ours"),
                                 ("centered aGRAPA (ablation)", s2, "-", "aGRAPA plug-in")):
            g = a[a.detector == name].groupby("alpha")
            r = (g.failures.mean() / g.bound.first()).sort_index(ascending=False)
            ax.plot(np.log(1 / r.index), r.values, color=c, lw=2 if ls == "-" else 1.5, ls=ls,
                    marker="o" if ls == "-" else "s", ms=4 if ls == "-" else 3, label=lab)
        ax.set(xlabel=r"log(1/$\alpha$)", ylabel="failures / lower bound",
               title=r"(d) Gap closes as $\alpha \to 0$ ($\mu_1$=.25)", ylim=(0.9, 2.3))
    for ax in axes:
        ax.legend(frameon=False, fontsize=7.5, ncol=2 if ax is axes[-1] and dfa is not None else 1)
        ax.grid(True, color=grid, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200)
    fig.savefig(Path(path).with_suffix(".pdf"))
    print("wrote", path)


if __name__ == "__main__":
    main()
