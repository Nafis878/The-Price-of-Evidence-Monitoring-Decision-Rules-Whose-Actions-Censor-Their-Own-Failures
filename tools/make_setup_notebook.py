"""Generate notebooks/00_setup_data.ipynb.

The notebook runs ``phmbench.data.fetch`` (embedded verbatim with the rest of ``phmbench.data``,
so the notebook and the package never diverge) with Google Drive as the output folder: each raw
dataset is downloaded to Colab's temporary disk, converted, and only the compact processed files
are saved to Drive. The same code runs locally as ``python -m phmbench.data.fetch --out data``.

Usage: python tools/make_setup_notebook.py [output.ipynb]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "00_setup_data.ipynb"
PACKAGE_FILES = ["phmbench/__init__.py", "phmbench/data/__init__.py", "phmbench/data/ncmapss_prep.py",
                 "phmbench/data/severson_prep.py", "phmbench/data/dashlink_prep.py",
                 "phmbench/data/fetch.py"]

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md(r"""
# 00 — Dataset setup (run once, in Google Colab)

Raw data is **not** kept in Google Drive. Each file is downloaded to Colab's temporary disk,
converted to compact Parquet/NPZ files, and only those are saved to
`MyDrive/phmbench-project/datasets/` (about 1 GB in total). `datasets/MANIFEST.json` records the
source URL and SHA-256 of every raw download and every saved file, so the raw data can be
re-downloaded and verified at any time.

| Drive folder | Source (raw size) | Saved |
|---|---|---|
| `cmapss/` | NASA C-MAPSS FD001–FD004 (12 MB zip) | the original text files |
| `ncmapss/` | NASA N-CMAPSS DS01–DS08 (15.8 GB zip) + PHM 2021 validation file (2.9 GB) | per-flight table + 0.1 Hz series, per file and split |
| `battery_severson/` | Severson et al. 2019 / MATR, 4 batches (10.9 GB) | cells, per-cycle summary, discharge curves |

* Use a **CPU runtime**. Expect about 1 hour.
* **Safe to re-run**: anything already in the manifest is skipped. If Colab disconnects, run all again.
""")

code(r"""
from google.colab import drive
drive.mount('/content/drive')

import pathlib, shutil, sys
DRIVE_ROOT = pathlib.Path('/content/drive/MyDrive/phmbench-project')
DATA = DRIVE_ROOT / 'datasets'
assert DATA.exists(), f'{DATA} not found: is the phmbench-project folder in the top level of My Drive?'
SCRATCH = pathlib.Path('/content/scratch')
SCRATCH.mkdir(exist_ok=True)
free_gb = shutil.disk_usage('/content').free / 1e9
print(f'Colab temporary disk free: {free_gb:.0f} GB (needs about 35 GB at peak)')
assert free_gb > 35, 'Not enough temporary disk: use Runtime > Disconnect and delete runtime, then reconnect.'
""")

package = {p: (ROOT / p).read_text(encoding="utf-8") for p in PACKAGE_FILES}
code("# The project's data code (phmbench.data), embedded so this notebook is self-contained.\n"
     f"PACKAGE = {json.dumps(package, indent=1)}\n"
     r"""
PKG_ROOT = pathlib.Path('/content/phmbench_src')
for rel, src in PACKAGE.items():
    p = PKG_ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src)
sys.path.insert(0, str(PKG_ROOT))
from phmbench.data import fetch
print('phmbench data code loaded')
""")

code(r"""
fetcher = fetch.Fetcher(DATA, SCRATCH)
fetcher.run()
""")

md(r"""
## Check the results

Shows what is in Drive and opens one table from each dataset.
""")

code(r"""
import pandas as pd

fetcher.summary()

fl = sorted((DATA / 'ncmapss').glob('*_dev_flights.parquet'))
print('\nN-CMAPSS flight tables:', [p.name for p in fl])
df = pd.read_parquet(fl[0])
print(fl[0].name, df.shape, '| units', df.unit.nunique(), '| columns:', list(df.columns[:12]), '...')

cells = pd.concat(pd.read_parquet(p) for p in sorted((DATA / 'battery_severson').glob('*_cells.parquet')))
print('\nBattery cells:', len(cells), '| per batch:', cells.batch.value_counts().sort_index().to_dict())
print(cells.head())

fd1 = pd.read_csv(DATA / 'cmapss' / 'train_FD001.txt', sep=r'\s+', header=None)
print('\nC-MAPSS train_FD001', fd1.shape, '| units', fd1[0].nunique())
""")

code(r"""
drive.flush_and_unmount()   # make sure everything has finished uploading to Drive
print('Done. Drive unmounted.')
""")

nb = {
    "cells": cells,
    "metadata": {"colab": {"provenance": [], "name": "00_setup_data.ipynb"},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 0,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", OUT)
