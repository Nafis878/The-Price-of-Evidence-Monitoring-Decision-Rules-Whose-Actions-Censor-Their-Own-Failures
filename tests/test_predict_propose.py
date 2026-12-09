import numpy as np
import pandas as pd

from phmbench.certify import certify
from phmbench.data.schema import Fleet
from phmbench.env.replay import Replay, summarize
from phmbench.predict import GBMQuantile, check_causal, interval_report
from phmbench.propose import age_grid, quantile_threshold
from phmbench.specs import safety_spec


def _fleet(n=120, seed=0):
    """Wear grows like (t/life)^2 with noise; lives vary a lot, so condition beats age."""
    rng = np.random.default_rng(seed)
    assets, steps = [], []
    for i in range(n):
        life = int(rng.uniform(80, 220))
        t = np.arange(1, life + 1)
        op = rng.choice([0.0, 1.0], size=life)
        wear = (t / life) ** 2
        assets.append({"asset_id": f"a{i}", "domain": "d", "source": "s", "subset": "S", "split": "train", "eol": life})
        steps.append(pd.DataFrame({"asset_id": f"a{i}", "t": t, "w.op": op,
                                   "x.s": 5 * op + wear + rng.normal(0, 0.05, life)}))   # sensor depends on condition
    return Fleet.build(pd.DataFrame(assets), pd.concat(steps))


def test_predictor_learns_normalises_and_is_causal():
    f = _fleet()
    p = GBMQuantile(cap=60, n_estimators=150).fit(f, f.ids[:60])
    assert "x.s" in p.norm                                    # operating condition explains the sensor
    rep = interval_report(p, f, f.ids[60:])
    assert rep["rmse_median"] < 15
    assert check_causal(p, f.trajectory(f.ids[70]), 40)
    q = p.predict_steps(f.trajectory(f.ids[70]))
    assert list(q.columns) == ["p.q10", "p.q50", "p.q90"] and (np.diff(q.to_numpy(), axis=1) >= 0).all()


def test_condition_rules_beat_age_rules_at_equal_guarantee():
    f = _fleet(200, seed=1)
    ids = f.ids
    pred = GBMQuantile(cap=60, n_estimators=150).fit(f, ids[:60])
    env = Replay(f, safety_spec(5), predictor=pred)
    cal, test = ids[60:130], ids[130:]
    out = {}
    for name, P in [("age", age_grid()), ("cbm", quantile_threshold("p.q10"))]:
        cands = P(env, ids[:60])
        assert cands[0].hash != cands[-1].hash
        res = certify(env, cands, cal, eps=0.1, delta=0.1)
        assert res.ok
        out[name] = summarize(env.run(res.certificate.rule_obj, test))
    assert out["cbm"]["cost_per_cycle"] < 0.8 * out["age"]["cost_per_cycle"]
    assert out["cbm"]["violation_rate"] <= 0.2
