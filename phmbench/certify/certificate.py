"""Certificates: a stored, checkable claim that a rule meets a spec on a population of assets.

**Claim (PAC, the default).** For assets exchangeable with the calibration assets, the probability
that an episode violates the spec is at most ``eps``; the procedure that issued the certificate is
wrong with probability at most ``delta``.

How a certificate is issued (``certify``):

* Each calibration asset is replayed under the rule; V_i = 1 if its episode violates the spec.
  Censored episodes are not allowed in calibration (their outcome is unknown).
* The exact one-sided Clopper-Pearson upper bound U(v, n, δ) on the violation probability is
  computed; the claim is certified iff U <= eps.
* **Selection.** If the rule was chosen among m candidates using the same calibration data, the
  test is run as a multiple-testing procedure (Learn-then-Test, Angelopoulos et al. 2021):
  ``fixed_sequence`` for families ordered from most to least conservative (e.g. replacement ages
  ascending), ``bonferroni`` otherwise. Calibration data must not have been used to *propose*
  the candidates; the orchestrator enforces this with disjoint data hashes.

The certificate also records the **scope**: sources/subsets and the operating envelope (range of
every ``w.*`` column) of the calibration assets. Assets outside the scope are not covered.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from phmbench.data.schema import Fleet
from phmbench.env.replay import Replay, summarize
from phmbench.rules.dsl import Rule


def clopper_pearson_upper(v: int, n: int, delta: float) -> float:
    """Exact (1-δ) upper confidence bound on a binomial proportion after v successes in n trials."""
    if n == 0:
        return 1.0
    return 1.0 if v >= n else float(beta.ppf(1 - delta, v + 1, n - v))


def min_assets(eps: float, delta: float) -> int:
    """Smallest n for which a zero-violation calibration set can certify (eps, delta)."""
    return int(np.ceil(np.log(delta) / np.log(1 - eps)))


@dataclass
class Certificate:
    rule: dict                    # rule JSON
    rule_hash: str
    rule_text: str
    spec: str
    eps: float
    delta: float
    method: str                   # e.g. "clopper-pearson/fixed_sequence(m=12)"
    n: int                        # calibration episodes
    violations: int
    upper_bound: float            # on the violation probability (already corrected for selection)
    scope: dict                   # {"sources": [...], "subsets": [...], "envelope": {col: [lo, hi]}}
    calibration_hash: str         # hash of the sorted calibration asset ids
    calibration_metrics: dict     # cost per cycle, failure rate, lost life on calibration
    predictor: str = ""
    issued_at: float = field(default_factory=time.time)
    issued_step: int | None = None        # position in a deployment stream (set by the orchestrator)
    revoked_step: int | None = None
    revocation_reason: str = ""
    cert_id: str = ""

    def __post_init__(self):
        if not self.cert_id:
            self.cert_id = hashlib.sha256(f"{self.rule_hash}|{self.spec}|{self.calibration_hash}|{self.eps}|"
                                          f"{self.delta}|{self.method}".encode()).hexdigest()[:12]

    @property
    def active(self) -> bool:
        return self.revoked_step is None

    def covers(self, fleet: Fleet, asset_id: str) -> bool:
        """Is this asset inside the certified scope (source/subset and operating envelope)?"""
        a = fleet.assets.set_index("asset_id").loc[asset_id]
        if a["source"] not in self.scope["sources"]:
            return False
        steps = fleet.steps[fleet.steps["asset_id"] == asset_id]
        for col, (lo, hi) in self.scope["envelope"].items():
            if col in steps and ((steps[col] < lo).any() or (steps[col] > hi).any()):
                return False
        return True

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Certificate":
        return Certificate(**d)

    @property
    def rule_obj(self) -> Rule:
        return Rule.from_json(self.rule)


def _scope(fleet: Fleet, ids) -> dict:
    a = fleet.assets[fleet.assets["asset_id"].isin(ids)]
    s = fleet.steps[fleet.steps["asset_id"].isin(ids)]
    env = {c: [float(s[c].min()), float(s[c].max())] for c in fleet.cols("w") if s[c].notna().any()}
    return {"sources": sorted(a["source"].unique()), "subsets": sorted(a["subset"].unique()), "envelope": env}


def _hash_ids(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


@dataclass
class CertifyResult:
    certificate: Certificate | None
    table: pd.DataFrame           # every candidate: n, violations, bound, tested, passed, metrics

    @property
    def ok(self) -> bool:
        return self.certificate is not None


def certify(replay: Replay, candidates: list[Rule], calib_ids, eps: float, delta: float,
            selection: str = "fixed_sequence", choose: str = "cost_per_cycle", predictor_name: str = "",
            violation_bounds=None) -> CertifyResult:
    """Test candidates on the calibration assets and certify the best one that passes.

    ``fixed_sequence``: candidates must be ordered from most to least conservative; they are tested
    at level δ in order and testing stops at the first failure (valid without any correction).
    ``bonferroni``: each candidate is tested at level δ/m. Among passing candidates the one with
    the lowest ``choose`` metric on the calibration data is certified; ``choose="last"`` takes the
    last passing candidate (the least conservative), which needs no outcome data beyond the bounds.

    ``violation_bounds(rule, ids) -> array of 0/1`` replaces the true violations by per-asset
    *upper bounds* (teardown-free calibration: unknown outcomes count as violations). The
    Clopper-Pearson test on upper bounds is conservative, so the certificate stays valid.
    """
    if selection not in ("fixed_sequence", "bonferroni"):
        raise ValueError("selection must be 'fixed_sequence' or 'bonferroni'")
    calib_ids = list(calib_ids)
    m = len(candidates)
    level = delta if selection == "fixed_sequence" else delta / m
    rows, results = [], {}
    stopped = False
    for i, rule in enumerate(candidates):
        out = replay.run(rule, calib_ids)
        if (out["status"] == "censored").any():
            raise ValueError("calibration assets must be fully observed (no censored episodes)")
        s = summarize(out)
        if violation_bounds is not None:
            s["violations"] = int(np.sum(violation_bounds(rule, calib_ids)))
        ub = clopper_pearson_upper(s["violations"], s["episodes"], level)
        tested = not stopped
        passed = tested and ub <= eps
        if selection == "fixed_sequence" and not passed:
            stopped = True
        rows.append({"i": i, "rule_hash": rule.hash, "rule": rule.text, "n": s["episodes"], "violations": s["violations"],
                     "upper_bound": ub, "tested": tested, "passed": passed, **{k: s[k] for k in
                     ("cost_per_cycle", "failure_rate", "mean_lost_life", "inspections_per_asset")}})
        results[i] = s
    table = pd.DataFrame(rows)
    ok = table[table["passed"]]
    if ok.empty:
        return CertifyResult(None, table)
    best = int(ok["i"].max()) if choose == "last" else int(ok.sort_values([choose, "i"]).iloc[0]["i"])
    rule, row = candidates[best], table.iloc[best]
    cert = Certificate(rule=rule.to_json(), rule_hash=rule.hash, rule_text=rule.text, spec=replay.spec.text, eps=eps,
                       delta=delta, method=f"clopper-pearson/{selection}(m={m})", n=int(row["n"]),
                       violations=int(row["violations"]), upper_bound=float(row["upper_bound"]),
                       scope=_scope(replay.fleet, calib_ids), calibration_hash=_hash_ids(calib_ids),
                       calibration_metrics={k: results[best][k] for k in
                                            ("cost_per_cycle", "failure_rate", "mean_lost_life", "inspections_per_asset")},
                       predictor=predictor_name)
    return CertifyResult(cert, table)


class CertificateStore:
    """Append-only JSON-lines log of certificates and their revocations (the episodic memory)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, cert: Certificate, event: str = "issued"):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": event, "time": time.time(), **cert.to_json()}) + "\n")

    def history(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
