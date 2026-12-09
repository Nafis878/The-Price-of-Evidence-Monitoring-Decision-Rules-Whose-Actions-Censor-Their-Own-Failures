"""Re-draw Figure 1 at the size it is printed (7.0 in wide), from the same data and with the same
plotting logic as experiments/price_of_evidence.py::plot (results/final2/price_of_evidence.pdf).
Only layout parameters differ (figure size, font sizes, line widths, legend placement): at 7 in the
original 14 in x 3.1 in figure would print with 4.5 pt text. No number is changed.

    python figures/relayout_fig1.py <project_root>   # reads <root>/results/sim2/price_of_evidence*_mu*.csv
"""
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("..")
EPS, ALPHA = 0.1, 0.05


def kl(a, b):
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def bound(mu, alpha=ALPHA):
    return mu * np.log(1 / alpha) / kl(mu, EPS)


df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/sim2/price_of_evidence_mu*.csv")))])
dfa = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/sim2/price_of_evidence_alpha_mu*.csv")))])

for f in glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    font_manager.fontManager.addfont(f)          # Times clone shipped with TeX Live; falls back to a system serif
ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
s1, s2, s3 = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.edgecolor": muted, "axes.labelcolor": ink, "axes.linewidth": 0.6,
                     "xtick.color": muted, "ytick.color": muted, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.titlepad": 3, "axes.labelpad": 2})
LW, MS, LEG = 1.3, 2.6, 6.6
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02)
ours = df[df.detector == "centered betting (ours)"]
mus = np.linspace(0.13, 0.52, 100)
pcol = {0.1: s1, 0.3: s2, 1.0: s3}


def ref(ax):
    ax.plot(mus, bound(mus), color=muted, lw=1.0, ls="--", label="bound (Thm 7)")


ax = axes[0]
ref(ax)
for p, g in ours.groupby("p"):
    m = g.groupby("mu1").failures.mean()
    ax.plot(m.index, m.values, color=pcol[p], lw=LW, marker="o", ms=MS, label=f"ours, $p$ = {p:g}")
ax.set(xlabel=r"post-change violation rate $\mu_1$", ylabel="failures before revocation", title="(a) Failures do not depend on $p$")
ax = axes[1]
ref(ax)
orc = df[(df.p == 0.3) & (df.detector == "oracle SPRT (knows mu1)")].groupby("mu1").failures.mean()
ax.plot(orc.index, orc.values, color=muted, lw=1.0, ls=":", marker="s", ms=2, label="oracle SPRT")
for name, c, lab in (("centered betting (ours)", s1, "ours"), ("plain IPCW betting", s2, "plain IPCW"),
                     ("Shiryaev-Roberts grid", s3, "Shiryaev–Roberts grid")):
    m = df[(df.p == 0.3) & (df.detector == name)].groupby("mu1").failures.mean()
    ax.plot(m.index, m.values, color=c, lw=LW, marker="o", ms=MS, label=lab)
ax.set(xlabel=r"post-change violation rate $\mu_1$", ylabel="failures before revocation", title="(b) Detectors at $p$ = 0.3")
ax = axes[2]
for p, g in ours.groupby("p"):
    m = g.groupby("mu1").assets.median()
    ax.plot(m.index, m.values, color=pcol[p], lw=LW, marker="o", ms=MS, label=f"$p$ = {p:g}")
ax.set(xlabel=r"post-change violation rate $\mu_1$", ylabel="assets until revocation (median)", title="(c) Delay scales like $1/p$")
for ax in axes[:3]:
    ax.set_yscale("log")
    ax.set_xticks([0.2, 0.3, 0.4, 0.5])
ax = axes[3]
a = dfa[dfa.mu1 == 0.25]
ax.axhline(1.0, color=muted, lw=1.0, ls="--", label="bound (Thm 7)")
for name, c, ls, lab in (("oracle SPRT (knows mu1)", muted, ":", "oracle SPRT"), ("centered betting (ours)", s1, "-", "ours"),
                         ("centered aGRAPA (ablation)", s2, "-", "aGRAPA")):
    g = a[a.detector == name].groupby("alpha")
    r = (g.failures.mean() / g.bound.first()).sort_index(ascending=False)
    ax.plot(np.log(1 / r.index), r.values, color=c, lw=LW if ls == "-" else 1.0, ls=ls,
            marker="o" if ls == "-" else "s", ms=MS if ls == "-" else 2, label=lab)
ax.set(xlabel=r"$\log(1/\alpha)$", ylabel="failures / lower bound", title=r"(d) Gap closes as $\alpha \to 0$",
       ylim=(0.9, 2.6))
for ax in axes:
    ax.legend(frameon=False, fontsize=LEG, ncol=1, handlelength=1.8, labelspacing=0.25,
              borderaxespad=0.2, columnspacing=0.8, handletextpad=0.5, loc="upper right")
    ax.grid(True, color=grid, lw=0.4)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig("figures/price_of_evidence_7in.pdf")
fig.savefig("figures/price_of_evidence_7in.png", dpi=300)
print("wrote figures/price_of_evidence_7in.pdf")
