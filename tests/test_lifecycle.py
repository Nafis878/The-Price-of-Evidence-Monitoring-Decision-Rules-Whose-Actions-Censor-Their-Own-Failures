import numpy as np
import pandas as pd

from phmbench.data.schema import Fleet
from phmbench.monitor import ClaimDetector, Never, TwoChannel
from phmbench.run.lifecycle import age_grid_proposer, make_scenario, run_lifecycle
from phmbench.specs import safety_spec


def _fleet(seed=0):
    """Population A lives ~200 cycles, population B ~90 (a harmful shift for age rules)."""
    rng = np.random.default_rng(seed)
    assets, steps = [], []
    for pop, mean_life, level in [("A", 200, 0.0), ("B", 90, 3.0)]:
        for i in range(120):
            aid = f"{pop}{i}"
            life = int(max(30, rng.normal(mean_life, 10)))
            assets.append({"asset_id": aid, "domain": "d", "source": "s", "subset": pop, "split": "train", "eol": life})
            t = np.arange(1, life + 1)
            steps.append(pd.DataFrame({"asset_id": aid, "t": t, "x.s": level + rng.normal(0, 1, life),
                                       "w.op": level + rng.normal(0, 0.1, life)}))
    return Fleet.build(pd.DataFrame(assets), pd.concat(steps))


def test_lifecycle_detects_harmful_shift_and_recertifies():
    f = _fleet()
    sc = make_scenario(f, "A->B", pre={"subset": "A"}, post={"subset": "B"}, n_proposal=20, n_calibration=40,
                       n_pre=30, n_post=80, seed=0, n_recal=25)
    eps, delta, spec = 0.1, 0.1, safety_spec(5)
    never = run_lifecycle(f, sc, spec, age_grid_proposer(), lambda c, s: Never(), eps, delta).metrics()
    two = run_lifecycle(f, sc, spec, age_grid_proposer(), lambda c, s: TwoChannel(eps, s, 0.05), eps, delta)
    m = two.metrics()
    assert never["silent_exposure"] > 20                  # the stale certificate keeps failing silently
    assert m["revocations"] >= 1 and m["false_revocations"] == 0
    claim = run_lifecycle(f, sc, spec, age_grid_proposer(), lambda c, s: ClaimDetector(eps, 0.05), eps, delta).metrics()
    assert m["revocation_delay_assets"] is not None and m["revocation_delay_assets"] < 30
    assert claim["revocation_delay_assets"] is None or m["revocation_delay_assets"] < claim["revocation_delay_assets"]
    assert m["silent_exposure"] < never["silent_exposure"] / 3
    assert m["certificates_issued"] >= 2                  # re-certified on post-change assets


def test_lifecycle_quiet_without_shift():
    f = _fleet(1)
    sc = make_scenario(f, "A", pre={"subset": "A"}, n_proposal=20, n_calibration=40, n_pre=60, seed=2)
    r = run_lifecycle(f, sc, safety_spec(5), age_grid_proposer(), lambda c, s: ClaimDetector(0.1, 0.05), 0.1, 0.1)
    m = r.metrics()
    assert m["revocations"] == 0 and m["certified_share"] == 1.0 and m["violation_rate"] <= 0.1
    assert len(sc.hash) == 16 and r.scenario["hash"] == sc.hash
