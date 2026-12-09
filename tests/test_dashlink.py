import json
import zipfile

import numpy as np
import pandas as pd
import scipy.io

from phmbench.data import dashlink_prep, fetch


def _var(x, rate):
    return {"data": np.asarray(x, dtype=float), "Rate": float(rate), "Units": "u", "Description": "d"}


def fake_flight(path, seconds=600, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(seconds)
    alt = np.clip(np.minimum(t, seconds - t) * 200.0, 0, 30_000)       # climb, cruise at 30,000 ft, descend
    d = {"ALT": _var(alt, 1), "MACH": _var(np.full(seconds * 4, 0.7), 4)}
    for k in range(1, 5):
        d[f"EGT_{k}"] = _var(550 + 10 * k + rng.normal(0, 1, seconds * 4), 4)   # 4 Hz signal
        d[f"N1_{k}"] = _var(np.full(seconds, 90.0 + k), 1)
        d[f"ESN_{k}"] = _var(np.full(seconds // 4, 8000 + k), 0.25)
    scipy.io.savemat(path, d)


def test_flight_rows(tmp_path):
    p = tmp_path / "687200104111158.mat"
    fake_flight(p)
    df = dashlink_prep.to_frame(dashlink_prep.flight_rows(p))
    assert len(df) == 4 and list(df.engine) == [1, 2, 3, 4]
    assert df.start.iloc[0] == pd.Timestamp("2001-04-11 11:58")
    assert df.max_alt.iloc[0] == 30_000 and 0 < df.cruise_s.iloc[0] < 600
    assert np.allclose(df.N1_cruise_mean, [91, 92, 93, 94])
    assert np.allclose(df.EGT_cruise_mean, [560, 570, 580, 590], atol=1)
    assert list(df.ESN) == [8001, 8002, 8003, 8004]
    assert np.isclose(df.MACH_cruise_mean.iloc[0], 0.7)


def test_dashlink_archive_in_fetch(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for i, stem in enumerate(["687200104111158", "687200104121200"]):
        fake_flight(src / f"{stem}.mat", seed=i)
    (src / "687200104131300.mat").write_bytes(b"not a mat file")      # damaged flights are skipped
    with zipfile.ZipFile(src / "Tail.zip", "w") as z:
        for p in sorted(src.glob("*.mat")):
            z.write(p, p.name)
    url = "file:///" + (src / "Tail.zip").resolve().as_posix()
    out = tmp_path / "data"
    fetch.Fetcher(out, tmp_path / "scratch").run(
        [("dashlink", url, "Tail_687_1.zip", (src / "Tail.zip").stat().st_size, "dashlink_zip")])
    df = pd.read_parquet(out / "dashlink" / "Tail_687_1_engine_flights.parquet")
    assert len(df) == 8 and df.flight.nunique() == 2
    assert "dashlink/Tail_687_1_engine_flights.parquet" in json.loads((out / "MANIFEST.json").read_text())["files"]
