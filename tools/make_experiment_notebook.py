"""Generate notebooks/01_llm_experiments.ipynb: Track L with the LLM proposer on a free Colab/Kaggle T4.

The whole ``phmbench`` package and ``experiments/track_l.py`` are embedded verbatim, so the notebook
runs exactly the tested code. Data is read from the processed files already in Google Drive
(``MyDrive/phmbench-project/datasets``) and results are written to ``MyDrive/phmbench-project/results``.

Usage: python tools/make_experiment_notebook.py [output.ipynb]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "01_llm_experiments.ipynb"
FILES = sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "phmbench").rglob("*.py")) + \
    ["experiments/track_l.py"]

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# 01 — Certified lifecycle with an LLM rule proposer (GPU)

Runs `experiments/track_l.py` with the open-weight LLM proposer (Qwen2.5-7B-Instruct, 4-bit) and the
two-channel monitor. Use **Colab, Runtime → T4 GPU** (N-CMAPSS needs ~35 GB temporary disk, more than
Kaggle gives). The data is downloaded from the original servers and converted on the Colab disk
(C-MAPSS ~1 min, N-CMAPSS ~15 min); only results are written to `MyDrive/phmbench-project/results`.
Re-running skips finished downloads.
""")

code("""
from google.colab import drive
drive.mount('/content/drive')
import os, pathlib, subprocess, sys
DATA = '/content/data'
RESULTS = pathlib.Path('/content/drive/MyDrive/phmbench-project/results'); RESULTS.mkdir(parents=True, exist_ok=True)
os.environ['PHMBENCH_DATA'] = DATA
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)
""")

code("!pip -q install bitsandbytes lightgbm h5py pyarrow")

src = {f: (ROOT / f).read_text(encoding="utf-8") for f in FILES}
code("# phmbench source, embedded verbatim\n"
     f"SRC = {json.dumps(src, indent=0)}\n"
     """
ROOTDIR = pathlib.Path('/content/phmbench_src')
for rel, text in SRC.items():
    p = ROOTDIR / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
os.chdir(ROOTDIR)
print(len(SRC), 'files written')
""")

code("""
# Which domains to run; each needs its source data (fetched once into /content/data).
DOMAINS = ['cmapss', 'ncmapss']
NEEDS = {'cmapss': 'cmapss.zip', 'ncmapss': 'ncmapss.zip', 'ncmapss-fc': 'ncmapss.zip'}
only = ','.join(sorted({NEEDS[d] for d in DOMAINS}))
!python -m phmbench.data.fetch --out {DATA} --only {only}
""")

code("""
SEEDS = 3
for DOMAIN in DOMAINS:
    !python experiments/track_l.py --domain {DOMAIN} --seeds {SEEDS} --proposers llm,cbm-q10 --monitors two-channel,claim \
        --out {RESULTS}/track_l_{DOMAIN}_llm.parquet
""")

code("""
import pandas as pd
cols = ['cost_per_cycle', 'violation_rate', 'silent_exposure', 'false_revocations', 'revocation_delay_assets']
for DOMAIN in DOMAINS:
    df = pd.read_parquet(f'{RESULTS}/track_l_{DOMAIN}_llm.parquet')
    print('==', DOMAIN); print(df.groupby(['shift', 'proposer', 'monitor'])[cols].mean().round(4))
    print(df[df.proposer == 'llm'][['shift', 'seed', 'rules']].to_string()[:3000])
""")

nb = {"cells": cells,
      "metadata": {"colab": {"provenance": [], "gpuType": "T4", "name": OUT.name},
                   "accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", OUT, "with", len(FILES), "embedded files")
