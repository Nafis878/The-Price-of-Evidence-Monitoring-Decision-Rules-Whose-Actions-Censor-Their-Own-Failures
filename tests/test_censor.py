"""Teardown-free observation: the preventive censoring paradox and randomized audits."""
import numpy as np
import pandas as pd
import pytest

from phmbench.censor import AuditDesign, observe
from phmbench.data.schema import Fleet
from phmbench.monitor import ClaimDetector
from phmbench.propose import age_grid
from phmbench.run.lifecycle import make_scenario, run_lifecycle
from phmbench.specs import safety_spec


def _asset(life, trigger, n=None, q10=None):
    n = n or life
    rul = (life - np.arange(1, n + 1)).astype(float)
    acts = np.array(["continue"] * n, dtype=object)
    if trigger is not None:
        acts[trigger:] = "replace"
    frame = pd.DataFrame({"t": np.arange(1, n + 1)})
    if q10 is not None:
        frame["p.q10"] = q10
    return rul, frame, acts


def test_hidden_violation_needs_an_audit():
    rul, frame, acts = _asset(100, 90)                 # RUL at trigger = 9 < k = 20: hidden violation
    for mode, loss in (("teardown", 1.0), ("failures", 0.0)):
        ob = observe(rul, frame, acts, 20, AuditDesign(mode=mode), np.random.default_rng(0))
        assert ob.violated and ob.loss == loss
    ob = observe(rul, frame, acts, 20, AuditDesign(mode="ipcw", p=1.0), np.random.default_rng(0))
    assert ob.audited and ob.loss == 1.0
    ex = ob.exec_actions                                # the replacement was postponed: the asset fails
    assert (ex[:99] == "continue").all() or np.flatnonzero(ex == "replace")[0] > 90


def test_audit_of_a_safe_unit_reveals_safety():
    rul, frame, acts = _asset(200, 150)                # RUL at trigger = 49 >= k = 20
    ob = observe(rul, frame, acts, 20, AuditDesign(mode="ipcw", p=1.0), np.random.default_rng(0))
    assert not ob.violated and not ob.vplus and ob.loss == 0.0
    assert np.flatnonzero(ob.exec_actions == "replace")[0] == 150 + 19


def test_shield_abort_counts_as_near_miss():
    q10 = np.full(200, 50.0)
    q10[160:] = 1.0                                     # shield fires 10 steps into the audit delay
    rul, frame, acts = _asset(200, 150, q10=q10)
    ob = observe(rul, frame, acts, 20, AuditDesign(mode="ipcw", p=0.5, k_crit=2), np.random.default_rng(1))
    assert not ob.violated and ob.vplus                 # truly safe, but a near-miss
    if ob.audited:
        assert ob.shield_abort and ob.loss == 2.0
        assert np.flatnonzero(ob.exec_actions == "replace")[0] == 160


@pytest.mark.parametrize("p", [0.1, 0.3])
def test_ipcw_loss_is_unbiased_for_vplus(p):
    rng = np.random.default_rng(0)
    lives = rng.integers(120, 220, 300)
    assets = [_asset(int(L), 140) for L in lives]
    true = np.mean([observe(*a, 20, AuditDesign(mode="teardown"), rng).vplus for a in assets])
    est = np.mean([np.mean([observe(*a, 20, AuditDesign(mode="ipcw", p=p), rng).loss for a in assets])
                   for _ in range(60)])
    assert abs(est - true) < 0.02


def test_failures_count_without_audit():
    rul, frame, acts = _asset(100, None)                # rule never triggers: in-service failure
    ob = observe(rul, frame, acts, 20, AuditDesign(mode="failures"), np.random.default_rng(0))
    assert ob.violated and ob.loss == 1.0


def _hidden_shift_fleet(seed=0):
    """A lives ~200, B ~175: an age rule certified on A replaces B assets with 10-20 cycles left,
    a margin violation (k = 30) that never shows up as a failure."""
    rng = np.random.default_rng(seed)
    assets, steps = [], []
    for pop, mu in (("A", 200), ("B", 175)):
        for i in range(150):
            life = int(rng.normal(mu, 4))
            aid = f"{pop}{i}"
            assets.append({"asset_id": aid, "domain": "d", "source": "s", "subset": pop, "split": "train", "eol": life})
            steps.append(pd.DataFrame({"asset_id": aid, "t": np.arange(1, life + 1),
                                       "x.s": rng.normal(0, 1, life), "w.op": rng.normal(0, .1, life)}))
    return Fleet.build(pd.DataFrame(assets), pd.concat(steps))


def test_paradox_and_audits_in_the_lifecycle():
    f = _hidden_shift_fleet()
    sc = make_scenario(f, "A->B", pre={"subset": "A"}, post={"subset": "B"}, n_proposal=20, n_calibration=40,
                       n_pre=30, n_post=120, seed=0, n_recal=30)
    spec, k = safety_spec(30), 30
    run = lambda design: run_lifecycle(f, sc, spec, age_grid(n=40, low=0.5, high_quantile=0.9),
                                       lambda c, s: ClaimDetector(0.1, 0.05), 0.1, 0.1, observation=design,
                                       margin=k).metrics()
    oracle, naive = run(AuditDesign(mode="teardown")), run(AuditDesign(mode="failures"))
    audit = run(AuditDesign(mode="ipcw", p=0.3, shield_feature=None))
    assert naive["post_change_failures"] == 0 and naive["silent_exposure"] > 50   # hidden decay
    assert naive["revocations"] == 0                                              # failures never come
    assert oracle["revocations"] >= 1 and audit["revocations"] >= 1
    assert audit["false_revocations"] == 0 and audit["silent_exposure"] < naive["silent_exposure"] / 2


def test_ladder_exploration_is_safe_and_recertifies():
    """After a revocation, exploration climbs an age ladder from the safe default instead of trusting
    the revoked predictor: no exploration failures on this fleet, and a new certificate is issued."""
    f = _hidden_shift_fleet()
    sc = make_scenario(f, "A->B", pre={"subset": "A"}, post={"subset": "B"}, n_proposal=20, n_calibration=40,
                       n_pre=30, n_post=150, seed=0, n_recal=30)
    m = run_lifecycle(f, sc, safety_spec(30), age_grid(n=40, low=0.5, high_quantile=0.9),
                      lambda c, s: ClaimDetector(0.1, 0.05), 0.1, 0.1, margin=30,
                      observation=AuditDesign(mode="ipcw", p=0.3, shield_feature=None)).metrics()
    assert m["revocations"] >= 1 and m["explored_assets"] > 0
    assert m["explored_failures"] <= 1
    assert m["certificates_issued"] >= 2


@pytest.mark.parametrize("p", [0.1, 0.3])
def test_centered_ipcw_loss_is_unbiased_and_neutral_when_unaudited(p):
    rng = np.random.default_rng(1)
    eps = 0.1
    lives = rng.integers(120, 220, 300)
    assets = [_asset(int(L), 140) for L in lives]
    d = AuditDesign(mode="ipcw", p=p, center=eps, shield_feature=None)
    true = np.mean([observe(*a, 20, AuditDesign(mode="teardown"), rng).vplus for a in assets])
    obs = [observe(*a, 20, d, rng) for a in assets for _ in range(40)]
    est = np.mean([o.loss for o in obs])
    assert abs(est - true) < 0.03
    assert all(o.loss == eps for o in obs if not o.audited and o.tau is not None)   # visible failures: 1
    assert min(o.loss for o in obs) >= d.min_loss() - 1e-12


def test_explore_guard_stops_at_margin():
    q10 = np.linspace(100, 0, 100)
    rul, frame, _ = _asset(100, None, q10=q10)
    from phmbench.censor import explore_actions
    plain = explore_actions(frame, AuditDesign(mode="ipcw", k_crit=2), horizon=95)
    guarded = explore_actions(frame, AuditDesign(mode="ipcw", k_crit=2, explore_guard=20), horizon=95)
    assert np.flatnonzero(guarded == "replace")[0] < np.flatnonzero(plain == "replace")[0]
    assert frame["p.q10"].iloc[np.flatnonzero(guarded == "replace")[0]] <= 20


def test_verify_on_alarm_escalates_audits_and_never_revokes_on_alarm_alone():
    from phmbench.monitor import TwoChannel
    m = TwoChannel(0.1, np.random.default_rng(0).normal(size=(30, 3)), 0.05, claim="betting", on_alarm="verify")
    for i in range(60):                                  # signatures far from calibration: alarm
        m.update_entry(i, np.full(3, 8.0))
    assert m.alarmed and not m.revoked
    rul, frame, acts = _asset(200, 150)
    ob = observe(rul, frame, acts, 20, AuditDesign(mode="ipcw", p=0.01, center=0.1), np.random.default_rng(0),
                 p_floor=1.0)
    assert ob.audited and ob.propensity == 1.0
