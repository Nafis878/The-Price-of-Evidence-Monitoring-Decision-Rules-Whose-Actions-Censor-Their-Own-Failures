import numpy as np
import pandas as pd
import pytest

from phmbench.data import ncmapss_prep
from phmbench.data.load import load, parse_policy
from phmbench.data.schema import Fleet
from tests.fake_data import fake_ncmapss


def _write_cmapss(folder, fd="FD001"):
    folder.mkdir(parents=True, exist_ok=True)
    rows = lambda unit, n: [" ".join(map(str, [unit, c, 0, 0, 100] + [float(c)] * 21)) for c in range(1, n + 1)]
    (folder / f"train_{fd}.txt").write_text("\n".join(rows(1, 5) + rows(2, 3)) + "\n")
    (folder / f"test_{fd}.txt").write_text("\n".join(rows(1, 2) + rows(2, 4)) + "\n")
    (folder / f"RUL_{fd}.txt").write_text("10\n7\n")


def test_cmapss_eol_and_rul(tmp_path):
    _write_cmapss(tmp_path / "cmapss")
    f = load("cmapss", subsets=["FD001"], root=tmp_path)
    a = f.assets.set_index("asset_id")
    assert a.loc["cmapss/FD001/train/u1", "eol"] == 5 and a.loc["cmapss/FD001/train/u2", "eol"] == 3
    assert a.loc["cmapss/FD001/test/u1", "eol"] == 12 and a.loc["cmapss/FD001/test/u2", "eol"] == 11
    assert a.loc["cmapss/FD001/test/u2", "observed_until"] == 4
    tr = f.trajectory("cmapss/FD001/train/u1")
    assert list(tr.rul) == [4, 3, 2, 1, 0]
    assert f.cols("w") == ["w.alt_kft", "w.Mach", "w.TRA"] and len(f.cols("x")) == 21
    assert f.select(split="test").ids == ["cmapss/FD001/test/u1", "cmapss/FD001/test/u2"]


def test_fleet_roundtrip_and_validation(tmp_path):
    _write_cmapss(tmp_path / "cmapss")
    f = load("cmapss", subsets=["FD001"], root=tmp_path)
    f.save(tmp_path / "fleet")
    g = Fleet.load(tmp_path / "fleet")
    pd.testing.assert_frame_equal(f.steps, g.steps)
    assert g.notes == f.notes
    bad = f.steps.copy()
    bad.loc[1, "t"] = 1                                     # t no longer increasing
    with pytest.raises(ValueError):
        Fleet.build(f.assets, bad)


def test_ncmapss_roles(tmp_path):
    out = tmp_path / "ncmapss"
    raw = tmp_path / "N-CMAPSS_DS02-006.h5"
    fake_ncmapss(raw, units=3, cycles=4, seconds=20, seed=2)
    ncmapss_prep.process_file(raw, out)
    f = load("ncmapss", root=tmp_path)
    assert set(f.assets["subset"]) == {"DS02"}
    assert "x.T24_mean" in f.cols("x") and "w.alt_mean" in f.cols("w") and "w.Fc" in f.cols("w")
    assert "h.HPT_eff_mod" in f.cols("h") and "h.hs" in f.cols("h")
    assert not any(c.startswith("x.") and "virtual" in c for c in f.steps.columns)
    r = f.rul()
    assert (r >= 0).all()


def _write_severson(folder, batch, n_cells, life=30, extra=5):
    folder.mkdir(parents=True, exist_ok=True)
    cells, summ, cc, ci, qd = [], [], [], [], []
    for i in range(n_cells):
        cid = f"{batch}_c{i}"
        n = life + extra
        cells.append({"cell": cid, "batch": batch, "index": i, "policy": "3.6C(80%)-3.6C",
                      "cycle_life": float(life), "n_summary_cycles": n, "n_curve_cycles": n})
        q = np.linspace(1.08, 0.85, n)
        summ.append(pd.DataFrame({"cell": cid, "IR": 0.017, "QCharge": q, "QDischarge": q, "Tavg": 30.0,
                                  "Tmax": 33.0, "Tmin": 28.0, "chargetime": 10.0, "cycle": np.arange(1, n + 1.0)}))
        cc += [cid] * n
        ci += list(range(n))
        qd.append(np.outer(q, np.linspace(0, 1, 100)))
    pd.DataFrame(cells).to_parquet(folder / f"{batch}_cells.parquet")
    pd.concat(summ).astype({"IR": "float32"}).to_parquet(folder / f"{batch}_summary.parquet")
    np.savez(folder / f"{batch}_curves.npz", cell=np.array(cc), cycle_index=np.array(ci),
             Qdlin=np.concatenate(qd).astype("float32"), Tdlin=np.zeros((len(cc), 100), "float32"),
             voltage_grid=np.linspace(3.6, 2.0, 100))


def test_severson_curation_and_continuation(tmp_path):
    folder = tmp_path / "battery_severson"
    _write_severson(folder, "batch_2017-05-12", n_cells=23)
    _write_severson(folder, "batch_2017-06-30", n_cells=17)
    f = load("severson", root=tmp_path)
    ids = set(f.ids)
    assert "severson/batch_2017-05-12/c8" not in ids                 # dropped: never reached 80%
    assert "severson/batch_2017-06-30/c7" not in ids                 # glued onto batch-1 cell 0
    assert len(f) == 23 - 5 + 17 - 5
    a = f.assets.set_index("asset_id")
    assert a.loc["severson/batch_2017-05-12/c0", "eol"] == 30 + 662
    tr = f.trajectory("severson/batch_2017-05-12/c0")
    assert tr.t[-1] == 35 + 35 and np.all(np.diff(tr.t) == 1)      # 35 own + 35 continued cycles, all before eol 692
    assert tr.w["w.C1"].iloc[0] == 3.6 and np.isnan(tr.x["x.dQ_logvar"].iloc[0])
    one = load("severson", batches=["batch_2017-06-30"], root=tmp_path)
    assert len(one) == 17 - 5 and any("dropped" in n for n in one.notes)


def test_parse_policy():
    assert parse_policy("5.3C(54%)-4C") == (5.3, 54.0, 4.0)
    assert parse_policy("80%)-4C") == (4.0, 80.0, 4.0)
    assert all(np.isnan(parse_policy("weird")))
