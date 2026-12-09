"""GRAPA claim detector: exact log-optimal plug-in, validity under the centered-IPCW null, Kelly limit."""
import numpy as np

from phmbench.monitor import BettingClaimDetector

EPS = 0.1


def _stream(det, mu, p, n, rng):
    for _ in range(n):
        v, a = rng.uniform() < mu, rng.uniform() < p
        det.update_outcome(0, EPS + (v - EPS) / p if a else EPS)
        if det.revoked:
            return True
    return False


def test_grapa_bet_is_kelly_for_centered_ipcw():
    # with constant p the optimal bet on an audited asset is the likelihood ratio Bern(mu)/Bern(eps)
    p, mu = 0.3, 0.25
    det = BettingClaimDetector(EPS, 0.05, loss_min=EPS - EPS / p, cap=0.99)
    hist = {round((1 - EPS) / p, 9): p * mu, round(-EPS / p, 9): p * (1 - mu), 0.0: 1 - p}
    lam = det._grapa_lam(hist)
    assert abs(lam / p - (mu - EPS) / (EPS * (1 - EPS))) < 1e-4


def test_grapa_valid_under_boundary_null():
    rng = np.random.default_rng(0)
    p, alpha, reps = 0.3, 0.1, 300
    fp = sum(_stream(BettingClaimDetector(EPS, alpha, loss_min=EPS - EPS / p, method="grapa"), EPS, p, 1500, rng)
             for _ in range(reps))
    assert fp / reps <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / reps)


def test_grapa_detects_and_beats_agrapa_at_small_alpha():
    rng = np.random.default_rng(1)
    p, mu, alpha = 0.3, 0.4, 1e-4

    def assets(method):
        out = []
        for _ in range(60):
            det = BettingClaimDetector(EPS, alpha, loss_min=EPS - EPS / p, method=method)
            n = 0
            while not det.revoked and n < 5000:
                n += 1
                _stream(det, mu, p, 1, rng)
            out.append(n)
        return np.mean(out)
    g, a = assets("grapa"), assets("agrapa")
    assert g < 5000 and g < a


def test_change_detection_starts_valid_under_null_and_start_weights_sum_to_one():
    from phmbench.monitor.monitors import _START_NORM
    n = np.arange(2, 10**6 + 1, dtype=float)
    assert abs(_START_NORM * (np.sum(1 / (n * np.log(n) ** 2)) + 1 / np.log(1e6)) - 1) < 1e-12
    rng = np.random.default_rng(3)
    p, alpha, reps = 0.3, 0.1, 200
    fp = sum(_stream(BettingClaimDetector(EPS, alpha, loss_min=EPS - EPS / p, method="grapa", starts=True), EPS, p, 1500, rng)
             for _ in range(reps))
    assert fp / reps <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / reps)


def test_hybrid_default_valid_under_boundary_null_and_detects():
    rng = np.random.default_rng(5)
    p, alpha, reps = 0.3, 0.1, 300
    det = BettingClaimDetector(EPS, alpha, loss_min=EPS - EPS / p)
    assert det.method == "hybrid" and det.lams.max() * (EPS / p) < 1    # 1 + lam x > 0 for every loss
    fp = sum(_stream(BettingClaimDetector(EPS, alpha, loss_min=EPS - EPS / p), EPS, p, 3000, rng)
             for _ in range(reps))
    assert fp / reps <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / reps)
    hits = sum(_stream(BettingClaimDetector(EPS, 0.05, loss_min=EPS - EPS / p), 0.3, p, 5000, rng) for _ in range(50))
    assert hits == 50


def test_hybrid_horizon_variant_uses_uniform_starts():
    det = BettingClaimDetector(EPS, 0.05, loss_min=EPS - EPS / 0.3, horizon=100)
    assert det._start_weight(100) == 0.01 and det._start_weight(101) == 0.0
