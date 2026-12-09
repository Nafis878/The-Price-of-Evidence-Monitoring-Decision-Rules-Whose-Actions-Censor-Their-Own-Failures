import json
import zipfile

import pandas as pd
import h5py

from phmbench.data import fetch, ncmapss_prep
from tests.fake_data import fake_matr, fake_ncmapss


def test_unit_by_unit_equals_whole_file(tmp_path):
    raw = tmp_path / "x.h5"
    fake_ncmapss(raw, units=4, cycles=3, seconds=31, seed=5)
    ncmapss_prep.process_file(raw, tmp_path)
    with h5py.File(raw) as f:
        layout = ncmapss_prep.split_layout(f, "dev")
        whole = ncmapss_prep.read_rows(f, "dev", layout, 0, f["A_dev"].shape[0])
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "x_dev_flights.parquet"),
                                  ncmapss_prep.flight_table(whole, layout))
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "x_dev_ts10s.parquet"),
                                  ncmapss_prep.downsampled(whole))


def _url(p):
    return "file:///" + p.resolve().as_posix()


def test_fetch_pipeline_offline(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "train_FD001.txt").write_text("1 1 0.5\n1 2 0.6\n")
    with zipfile.ZipFile(src / "CMAPSSData.zip", "w") as z:
        z.write(src / "train_FD001.txt", "train_FD001.txt")
    with zipfile.ZipFile(src / "cmapss.zip", "w") as z:          # zip inside a zip, as in the real file
        z.write(src / "CMAPSSData.zip", "6. Turbofan/CMAPSSData.zip")
    fake_ncmapss(src / "N-CMAPSS_DS01-005.h5", seed=1)
    with zipfile.ZipFile(src / "data_set.zip", "w") as z:
        z.write(src / "N-CMAPSS_DS01-005.h5", "data_set/N-CMAPSS_DS01-005.h5")
    with zipfile.ZipFile(src / "ncmapss.zip", "w") as z:
        z.write(src / "data_set.zip", "17. Turbofan 2/data_set.zip")
    fake_ncmapss(src / "val.h5", splits=("val",), with_names=False, groups=("A", "W", "X_s"))
    fake_matr(src / "b.mat")
    sources = [
        ("cmapss", _url(src / "cmapss.zip"), "cmapss.zip", (src / "cmapss.zip").stat().st_size, "keep_files"),
        ("ncmapss", _url(src / "ncmapss.zip"), "ncmapss.zip", (src / "ncmapss.zip").stat().st_size, "ncmapss_zip"),
        ("ncmapss", _url(src / "val.h5"), "V.h5", (src / "val.h5").stat().st_size, "ncmapss_h5"),
        ("battery_severson", _url(src / "b.mat"), "batch_x.mat", (src / "b.mat").stat().st_size, "matr"),
    ]
    out, scratch = tmp_path / "data", tmp_path / "scratch"
    f = fetch.Fetcher(out, scratch)
    f.run(sources)
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == [
        "MANIFEST.json",
        "battery_severson/batch_x_cells.parquet", "battery_severson/batch_x_curves.npz",
        "battery_severson/batch_x_summary.parquet",
        "cmapss/train_FD001.txt",
        "ncmapss/N-CMAPSS_DS01-005_dev_flights.parquet", "ncmapss/N-CMAPSS_DS01-005_dev_ts10s.parquet",
        "ncmapss/N-CMAPSS_DS01-005_test_flights.parquet", "ncmapss/N-CMAPSS_DS01-005_test_ts10s.parquet",
        "ncmapss/V_val_flights.parquet", "ncmapss/V_val_ts10s.parquet",
    ]
    assert list(scratch.iterdir()) == []                         # every raw file was deleted
    m = json.loads((out / "MANIFEST.json").read_text())
    assert len(m["raw"]) == 4 and all(len(v["sha256"]) == 64 for v in m["raw"].values())
    assert set(m["files"]) == set(files) - {"MANIFEST.json"}

    # A second run must not download or rewrite anything.
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.parquet")}
    fetch.Fetcher(out, scratch).run(sources)
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*.parquet")} == before
