"""Baseline rule proposers. A proposer returns candidate rules ordered from most to least
conservative, so certification can use fixed-sequence testing without a multiplicity correction.

Signature: ``proposer(replay, proposal_ids) -> list[Rule]``. Proposers may look only at the
proposal assets (and at the predictor already inside ``replay``), never at calibration assets.
"""
from __future__ import annotations

import numpy as np

from phmbench.rules.dsl import Rule


def age_grid(n: int = 30, low: float = 0.3, high_quantile: float = 0.6):
    """Replace at a fixed age: n ages from ``low`` x shortest proposal life to the ``high_quantile``."""
    def propose(replay, proposal_ids):
        lives = replay.fleet.assets.set_index("asset_id").loc[list(proposal_ids), "eol"].to_numpy()
        ages = sorted(set(int(a) for a in np.linspace(low * lives.min(), np.quantile(lives, high_quantile), n)))
        return [Rule.parse(f"when t >= {max(1, a)} do replace", name=f"age-{a}") for a in ages]
    propose.__name__ = "age_grid"
    return propose


def quantile_threshold(quantile: str = "p.q10", n: int = 30, high: float | None = None, smooth: int = 1):
    """Condition-based: replace when the predicted RUL quantile drops to θ. θ runs from ``high``
    (default: the predictor cap) down to 0, i.e. from most to least conservative."""
    def propose(replay, proposal_ids):
        top = high if high is not None else float(getattr(replay.predictor, "cap", 125.0))
        feat = quantile if smooth <= 1 else f"mean({quantile}, {smooth})"
        thetas = sorted(set(round(float(v), 1) for v in np.linspace(top, 0, n)), reverse=True)
        return [Rule.parse(f"when {feat} <= {th:g} do replace", name=f"{quantile}<={th:g}") for th in thetas]
    propose.__name__ = f"quantile_threshold({quantile})"
    return propose
