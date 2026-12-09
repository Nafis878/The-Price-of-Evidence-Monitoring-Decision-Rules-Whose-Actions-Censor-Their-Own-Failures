# phmbench

A benchmark for **maintenance rules that carry a safety guarantee and know when it has expired**.

Prognostics benchmarks usually score how well a model predicts remaining useful life. In a fleet,
though, decisions are made by **rules** ("replace when the 10% lower bound of predicted RUL drops
below 13 cycles"), and rules silently stop being safe when the fleet, the operating profile or the
failure mode changes. phmbench scores the whole lifecycle of a rule:

1. **certify**: an exact, selection-aware PAC bound on the share of assets that violate a temporal-logic
   safety spec (`P(violation rate > ε) ≤ δ`);
2. **monitor**: anytime-valid revocation from two evidence channels: outcomes (is the claim false?) and
   early-life signatures (is the calibration assumption broken?);
3. **recover**: a fleet directive, a safe default, and re-certification of a new rule (by grid, predictor
   thresholds, or an LLM with memory of past certificates).

Real data only in Tier R (exact replay of recorded lives): NASA C-MAPSS, PHM08, N-CMAPSS and the
Severson et al. battery cells. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/THEORY.md](docs/THEORY.md) and [docs/DECISIONS.md](docs/DECISIONS.md).

## Install and get the data

```bash
pip install -e ".[predict,test]"
python -m phmbench.data.fetch --out data          # downloads, converts, keeps only compact files
pytest                                            # ~1 min
```

`data/MANIFEST.json` records the URL and SHA-256 of every raw download and every processed file.

## Five-minute tour

```python
from phmbench.data.load import load
from phmbench.env.replay import Replay, summarize
from phmbench.specs import safety_spec
from phmbench.rules import Rule
from phmbench.certify import certify
from phmbench.predict import GBMQuantile
from phmbench.propose import quantile_threshold

fleet = load("cmapss", subsets=["FD001"])                 # assets table + steps table
train = fleet.select(split="test").ids                    # truncated units: fine for training
units = fleet.select(split="train").ids                   # complete lives: for certification
predictor = GBMQuantile(cap=125).fit(fleet, train + units[:30])

env = Replay(fleet, safety_spec(10), predictor=predictor) # "replaced with >= 10 cycles left"
candidates = quantile_threshold("p.q10")(env, units[:30]) # most conservative first
result = certify(env, candidates, units[30:70], eps=0.1, delta=0.1)
print(result.certificate.rule_text, result.certificate.upper_bound)
print(summarize(env.run(result.certificate.rule_obj, units[70:])))
```

## Add your own method

Every component is a small protocol; nothing in the core needs to change.

| Component | Interface | Examples in the box |
|---|---|---|
| Predictor | `fit(fleet, ids)`, `predict_steps(traj) -> DataFrame[p.*]` (causal) | `GBMQuantile` |
| Proposer | `proposer(replay, proposal_ids) -> list[Rule]` (most conservative first) | `age_grid`, `quantile_threshold`, `LLMProposer` |
| Monitor | `update_entry(id, signature)`, `update_outcome(id, violated)`, `.revoked` | `TwoChannel`, `ClaimDetector`, `AssumptionCTM`, `WindowTest`, `BernoulliCUSUM` |
| Spec | STL text, e.g. `G (rul <= 10 -> O replace)` | `safety_spec(k)` |

Rules are plain text in a small language (`when mean(x.T30, 10) > 1590 do inspect`), stored as JSON
with a content hash. They may read observations `x.*`, context `w.*`, predictor outputs `p.*` and age
`t`, and never the hidden ground truth `h.*`.

## Experiments

```bash
python experiments/track_l.py --domain cmapss --seeds 5     # full lifecycle under drift
```

## Layout

```
phmbench/data      fetch + convert sources, unified Fleet schema, loaders
phmbench/rules     rule language        phmbench/specs     STL specs, robustness
phmbench/env       Tier R replay        phmbench/certify   certificates (Clopper-Pearson + Learn-then-Test)
phmbench/monitor   revocation monitors  phmbench/propose   rule proposers (grid, predictor, LLM)
phmbench/predict   RUL predictors       phmbench/run       scenarios + lifecycle loop
```
