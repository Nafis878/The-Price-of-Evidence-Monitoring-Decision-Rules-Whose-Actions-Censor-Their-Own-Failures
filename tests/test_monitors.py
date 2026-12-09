import numpy as np
import pytest

from phmbench.monitor import (AssumptionCTM, BernoulliCUSUM, ClaimDetector, ClaimEProcess, Never, Periodic, TwoChannel,
                              WindowTest)


def _false_rate(make, p, n, reps, seed=0):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        m = make()
        for i in range(n):
            m.update_outcome(i, rng.uniform() < p)
            if m.revoked:
                hits += 1
                break
    return hits / reps


def _delay(make, p0, p1, change, n, reps, seed=1):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(reps):
        m = make()
        for i in range(n):
            m.update_outcome(i, rng.uniform() < (p1 if i >= change else p0))
            if m.revoked:
                d.append(i - change)
                break
    return np.array(d)


@pytest.mark.parametrize("make", [lambda: ClaimDetector(0.1, 0.05, horizon=300), lambda: ClaimEProcess(0.1, 0.05)])
def test_claim_monitors_are_valid_at_the_boundary(make):
    # Ville: at most alpha=5% false revocations; allow Monte-Carlo slack (150 reps)
    assert _false_rate(make, 0.1, 300, 150) <= 0.09


def test_naive_window_test_is_not_valid():
    assert _false_rate(lambda: WindowTest(0.1, 0.05, 30), 0.1, 300, 150) > 0.3


def test_detector_delay_does_not_grow_with_change_time():
    mk = lambda: ClaimDetector(0.1, 0.05, horizon=1000)
    early, late = _delay(mk, 0.05, 0.3, 50, 400, 60), _delay(mk, 0.05, 0.3, 300, 650, 60)
    assert (early >= 0).mean() > 0.95 and (late >= 0).mean() > 0.95
    assert abs(np.median(late) - np.median(early)) < 20 and np.median(late) < 80


def test_assumption_ctm_valid_and_detects_shift():
    rng = np.random.default_rng(3)
    cal = rng.normal(size=(60, 4))

    def run(shift, seed):
        m = AssumptionCTM(cal, 0.05, seed=seed)
        r = np.random.default_rng(seed)
        for i in range(150):
            m.update_entry(i, r.normal(size=4) + (shift if i >= 30 else 0))
            if m.revoked:
                return i
        return None

    null = [run(0.0, s) for s in range(100)]
    alt = [run(1.5, s) for s in range(30)]
    assert sum(r is not None for r in null) <= 9
    assert all(r is not None and r >= 25 for r in alt)


def test_baselines_and_two_channel():
    m = Periodic(every=3)
    for i in range(3):
        m.update_outcome(i, False)
    assert m.revoked
    n = Never()
    for i in range(100):
        n.update_outcome(i, True)
    assert not n.revoked
    c = BernoulliCUSUM(0.1)
    for i in range(20):
        c.update_outcome(i, True)
    assert c.revoked
    rng = np.random.default_rng(0)
    t = TwoChannel(0.1, rng.normal(size=(40, 3)), alpha=0.05)
    for i in range(40):
        t.update_entry(i, rng.normal(size=3) + 3.0)                      # big operating-profile shift
        if t.revoked:
            break
    assert t.revoked and t.reason.startswith("assumption")
