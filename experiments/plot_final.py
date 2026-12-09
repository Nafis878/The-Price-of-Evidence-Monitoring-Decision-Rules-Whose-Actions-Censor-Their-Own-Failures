"""Draw the price-of-evidence figure for the final detector from the paired runs in results/sim2.

    PYTHONPATH=. python experiments/plot_final.py     # writes results/final2/price_of_evidence.{png,pdf}
"""
import glob
from pathlib import Path

import pandas as pd

from experiments.price_of_evidence import plot

df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/sim2/price_of_evidence_mu*.csv"))])
dfa = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/sim2/price_of_evidence_alpha_mu*.csv"))])
Path("results/final2").mkdir(parents=True, exist_ok=True)
plot(df, Path("results/final2/price_of_evidence.png"), dfa)
