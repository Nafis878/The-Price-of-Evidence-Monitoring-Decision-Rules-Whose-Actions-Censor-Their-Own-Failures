"""Risk-directed assumption channel (RiskCTM) and its lifecycle wiring."""
import numpy as np
import pandas as pd

from phmbench.monitor import RiskCTM, TwoChannel
from phmbench.run.lifecycle import make_scenario, risk_value, run_lifecycle
from phmbench.propose import age_grid
from phmbench.specs import safety_spec
from tests.test_lifecycle import _fleet


def _run(shift, n=300, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    m = RiskCTM(rng.normal(0, 1, 30), alpha, seed=seed)
    for i in range(n):
        m.update_risk(i, rng.normal(shift if i >= 50 else 0.0, 1))
        if m.revoked:
            return i
    return None


def test_risk_ctm_valid_under_null():
    false = np.mean([_run(0.0, seed=s) is not None for s in range(200)])
    assert false <= 0.08                                   # alpha = 0.05 plus Monte Carlo slack


def test_risk_ctm_detects_harmful_but_not_harmless_direction():
    harmful = [_run(-1.5, seed=s) for s in range(40)]     # lower predicted RUL = riskier
    assert np.mean([d is not None for d in harmful]) >= 0.9
    harmless = [_run(+1.5, seed=s) for s in range(40)]    # higher predicted RUL: no evidence
    assert np.mean([d is not None for d in harmless]) <= 0.1


def test_risk_value_respects_in_service_filter():
    frame = pd.DataFrame({"t": np.arange(1, 11), "p.q10": np.arange(10.0, 0, -1)})
    acts = np.array(["continue"] * 10, dtype=object)
    assert risk_value(frame, acts, 4) == 7.0
    acts[2] = "replace"                                    # replaced at step 3, before the checkpoint
    assert risk_value(frame, acts, 4) is None
    assert risk_value(frame, np.array(["continue"] * 10, dtype=object), 11) is None


class _Pred:
    """Stand-in predictor: lower quantile = a noisy function of the sensor level."""
    def predict_steps(self, traj):
        x = traj.x["x.s"].to_numpy(float)
        return pd.DataFrame({"p.q10": 100 - 20 * x})


def test_three_channel_in_lifecycle():
    f = _fleet()
    sc = make_scenario(f, "A->B", pre={"subset": "A"}, post={"subset": "B"}, n_proposal=20, n_calibration=40,
                       n_pre=30, n_post=80, seed=0, n_recal=25)
    seen = []

    def factory(c, s, r):
        seen.append(len(r))
        return TwoChannel(0.1, s, 0.05, risk_values=r)
    res = run_lifecycle(f, sc, safety_spec(5), age_grid(), factory, 0.1, 0.1, predictor=_Pred(), risk_at=20)
    m = res.metrics()
    assert seen and seen[0] >= 30
    assert m["revocations"] >= 1 and m["false_revocations"] == 0


def test_betting_claim_detector_valid_under_ipcw_null_and_detects():
    from phmbench.monitor import BettingClaimDetector
    rng = np.random.default_rng(0)
    false = 0
    for _ in range(200):                                  # null: IPCW losses with mean exactly eps
        d = BettingClaimDetector(0.1, 0.05)
        for _ in range(400):
            v = rng.uniform() < 0.1
            d.update_outcome(0, (v / 0.3) if rng.uniform() < 0.3 else 0.0)
            if d.revoked:
                false += 1
                break
    assert false / 200 <= 0.08
    d = BettingClaimDetector(0.1, 0.05)
    for t in range(300):
        d.update_outcome(0, float(rng.uniform() < 0.4))
        if d.revoked:
            break
    assert d.revoked and t < 80
