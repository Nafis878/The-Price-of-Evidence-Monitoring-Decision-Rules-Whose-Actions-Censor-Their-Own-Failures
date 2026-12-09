import numpy as np
import pandas as pd

from phmbench.data import ncmapss_prep, severson_prep
from tests.fake_data import fake_matr, fake_ncmapss


def test_ncmapss_dev_test(tmp_path):
    raw = tmp_path / "N-CMAPSS_DS99.h5"
    n = fake_ncmapss(raw, units=2, cycles=3, seconds=25)
    written = ncmapss_prep.process_file(raw, tmp_path / "out")
    assert sorted(p.name for p in written) == sorted(
        f"N-CMAPSS_DS99_{s}_{t}.parquet" for s in ("dev", "test") for t in ("flights", "ts10s"))

    fl = pd.read_parquet(tmp_path / "out" / "N-CMAPSS_DS99_dev_flights.parquet")
    assert len(fl) == 2 * 3                                   # one row per (unit, cycle)
    assert fl["n_samples"].sum() == n
    assert {"T24_mean", "T24_std", "alt_max", "SmFan_min", "HPT_eff_mod", "RUL", "Fc", "hs"} <= set(fl.columns)
    assert fl.loc[fl.cycle == 3, "RUL"].eq(0).all()
    assert fl.loc[fl.cycle == 3, "hs"].eq(0).all() and fl.loc[fl.cycle < 3, "hs"].eq(1).all()

    ts = pd.read_parquet(tmp_path / "out" / "N-CMAPSS_DS99_dev_ts10s.parquet")
    assert (ts["t"] % 10 == 0).all()
    expected = sum(-(-(25 + c) // 10) for _ in range(2) for c in (1, 2, 3))  # ceil(len/10) per flight
    assert len(ts) == expected
    assert ts["T24"].dtype == np.float32 and ts["unit"].dtype == np.int32


def test_ncmapss_validation_file_without_names(tmp_path):
    raw = tmp_path / "val.h5"
    fake_ncmapss(raw, splits=("val",), with_names=False, groups=("A", "W", "X_s"))
    ncmapss_prep.process_file(raw, tmp_path)
    fl = pd.read_parquet(tmp_path / "val_val_flights.parquet")
    assert {"alt_mean", "Wf_max", "Fc", "hs"} <= set(fl.columns)
    assert "RUL" not in fl.columns


def test_severson_batch(tmp_path):
    raw = tmp_path / "batch.mat"
    fake_matr(raw, n_cells=3, n_cycles=6)
    severson_prep.process_batch(raw, tmp_path / "out", "b1")
    cells = pd.read_parquet(tmp_path / "out" / "b1_cells.parquet")
    assert cells["policy"].tolist() == ["3.6C(80%)-3.0C", "3.6C(80%)-3.1C", "3.6C(80%)-3.2C"]
    assert cells["cycle_life"].tolist() == [100.0, 101.0, 102.0]
    summ = pd.read_parquet(tmp_path / "out" / "b1_summary.parquet")
    assert len(summ) == 3 * 6 and {"QDischarge", "IR", "cycle"} <= set(summ.columns)
    z = np.load(tmp_path / "out" / "b1_curves.npz")
    assert z["Qdlin"].shape == (3 * 5, 100)                   # empty cycle 0 dropped, 1000 -> 100 points
    assert z["cycle_index"].min() == 1
    assert np.isclose(z["voltage_grid"][0], 3.6) and z["voltage_grid"].shape == (100,)
