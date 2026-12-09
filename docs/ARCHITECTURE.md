# phmbench: benchmark architecture

**Status:** design draft, 2026-11-11. Target: IJCAI-27 (benchmark + reference method).
**One-line purpose:** measure whether a maintenance decision rule keeps a *stated safety guarantee*
over an asset fleet's life, notices when that guarantee stops holding, and recovers, not just
whether a model predicts remaining useful life (RUL) accurately.

---

## 1. Why a new benchmark

Existing PHM benchmarks score a **predictor** on a fixed split (RMSE, NASA score). Deployed
maintenance is decided by a **rule** built on top of predictions ("inspect when the 90% lower RUL
bound drops below 15 cycles"). Rules are tuned once and then silently degrade when the fleet,
the operating profile or the failure mode changes. Nothing measures:

1. whether a rule's safety claim is **certified** (a bound with stated risk ε and confidence δ),
2. whether the claim is **revoked in time** when drift makes it false,
3. how quickly a **new certified rule** is found afterwards, and at what cost.

phmbench scores that whole lifecycle. Every component is a plug-in, so the benchmark outlives any
specific model, LLM or monitoring method. This is what makes it durable.

## 2. Design principles

| Principle | Consequence |
|---|---|
| Decisions, not predictions, are scored | Predictor accuracy is a secondary metric; headline metrics are safety and cost of the decisions. |
| Every guarantee is explicit and checkable | A rule only counts as "certified" with a certificate object (§4.5) whose claim is tested against held-out reality. |
| Drift with known ground truth | Scenarios inject shift at recorded change points, so detection delay and false alarms are measurable. |
| Real data first, simulation labelled | Results are always reported on real replay (Tier R); surrogate/interventional tiers are clearly marked. |
| Everything swappable | Predictors, rule proposers (incl. LLMs), certifiers and monitors share small interfaces and a registry. |
| Free-compute friendly | Everything runs on CPU except deep predictors and the LLM proposer (one T4, 4-bit ~7B). |
| Frozen and hashed | Data files, splits and scenario streams carry SHA-256 in `MANIFEST.json`; a result is tied to exact inputs. |

## 3. Layered architecture

```
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │ L8  Orchestrator & tracks   lifecycle loop · configs · seeds · run logs       │
 ├───────────────────────────────────────────────────────────────────────────────┤
 │ L7  Metrics & leaderboard   safety · detection · utility · recovery · cost    │
 ├──────────────┬──────────────┬──────────────┬──────────────┬───────────────────┤
 │ L6 Proposer  │ L5 Monitor   │ L4 Certifier │ L3 Rules +   │ L2 Predictor      │
 │ grid / tree  │ static, CUSUM│ binomial,    │    Specs     │ quantile RUL      │
 │ RL-distill / │ ADWIN, conf. │ conformal,   │ rule DSL,    │ model zoo (GBM,   │
 │ LLM + memory │ martingale   │ weighted     │ STL specs    │ CNN, LSTM, TFM)   │
 ├──────────────┴──────────────┴──────────────┴──────────────┴───────────────────┤
 │ L1  Environment & scenarios Tier R replay · Tier S surrogate twin ·           │
 │                             Tier I interventional · drift streams             │
 ├───────────────────────────────────────────────────────────────────────────────┤
 │ L0  Data                    unified lifecycle schema · domain adapters        │
 │                             (exists: phmbench/data/*, MANIFEST.json)          │
 └───────────────────────────────────────────────────────────────────────────────┘
```

Data flows upward. The lifecycle loop (§5) is the only place the layers meet.

## 4. Layers

### 4.0 L0 Data: one schema for every domain

Every dataset becomes a set of **trajectories**, one per asset (engine unit, battery cell):

| Field | Meaning | N-CMAPSS | C-MAPSS / PHM08 | Severson |
|---|---|---|---|---|
| `asset_id`, `group` | unit and its fleet/sub-dataset | unit, DS01…DS08c | unit, FD00x | cell, batch |
| `t` | life index | flight cycle | cycle | charge cycle |
| `W` | operating context (not controllable by the rule) | alt, Mach, TRA, T2, flight class `Fc` | 3 op. settings | charging policy |
| `X` | observations | 14 sensors (+14 virtual) per-flight stats | 21 sensors | IR, Q, T, ΔQ(V) curve features |
| `H` | latent health, if known | 10 health parameters `T` | n/a | capacity fade |
| `y` | end-of-life: RUL, failure time, censoring | RUL, `hs` onset | RUL (train) | cycle life |

`phmbench.data.schema.Trajectory` holds these as aligned arrays. Adapters (`ncmapss`, `cmapss`,
`phm08`, `severson`) read the Parquet/NPZ files we already produce. `H` is optional and *never*
visible to rules or predictors; it is used only by Tier S and for diagnosing drift.

### 4.1 L1 Environment and scenarios

**Decision process.** At each life step an agent sees `(W, X)` history plus predictor outputs and
chooses an action. One episode = one asset from fresh to maintenance or failure.

| Action | Tier R (real replay) | Tier I (interventional) |
|---|---|---|
| `continue` | ✔ | ✔ |
| `inspect` (pay cost, reveal health state `hs`) | ✔ | ✔ |
| `replace` / `maintain` (ends episode, lost life = true RUL) | ✔ | ✔ |
| `derate` (engines: lower TRA) / `slow-charge` (batteries) | ✗ | ✔ |

**Three tiers:**

* **Tier R (replay)**: real trajectories, exact outcomes. Only actions that don't change the
  future are allowed. This is the tier every result must include.
* **Tier S (surrogate twin fleet)**: solves the small-n problem (N-CMAPSS has under 100 units, so
  certifying ε = 0.05 at δ = 0.05 needs ≥ 59 violation-free calibration assets). A learned surrogate
  `X = f(W, H)` is trained on N-CMAPSS's millions of 1 Hz rows (the true `H` is given). New assets
  are generated by sampling health trajectories (fitted per fault mode) and real flight-profile
  sequences. Fidelity is reported against held-out real units, and Tier S results are always shown
  next to Tier R.
* **Tier I (interventional)**: Tier S plus actions that change degradation. For engines, derating
  maps to lower TRA in `W` and a slower health trajectory (a documented, swappable time-warp model).
  For batteries the evidence is real: Severson cells were cycled under different charging policies,
  so policy → cycle life is learned from data. This tier creates **policy-induced shift**: the rule's
  own actions move the data it is certified on.

**Scenarios** are frozen streams: `(calibration pool, deployment stream, change points, shift type)`.

| Shift type | How it is built | Real data |
|---|---|---|
| Operating profile | calibrate on flight class 1, deploy stream switches to class 3 | N-CMAPSS `Fc` |
| Failure mode | calibrate on one fault mode, stream switches DS (e.g. HPT → HPT+LPT) | N-CMAPSS DS01…DS08 (fault modes checked from which `T` columns move) |
| Operating conditions | FD001 → FD002 (1 → 6 conditions) | C-MAPSS |
| Fault mode (classic) | FD001 → FD003 (1 → 2 fault modes) | C-MAPSS |
| Fleet / batch | batch 2017-05 → 2018-04 | Severson |
| Policy-induced | rule's derate/charge actions change degradation | Tier I |
| No shift (control) | stationary stream | all, used to measure false revocations |

Each stream is saved as an ordered list of asset ids (or a generator seed for Tier S) and hashed.

### 4.2 L2 Predictors

```python
class Predictor(Protocol):
    def fit(self, trajectories: list[Trajectory]) -> None: ...
    def predict(self, history: Trajectory, t: int) -> RULDistribution: ...   # quantiles q05..q95
```

The model zoo is where **model-architecture comparison** happens: gradient boosting, 1D-CNN, LSTM,
Transformer, plus conformalised versions of each. They are scored twice: (a) classic RMSE / NASA
score / interval coverage, and (b) **decision impact**, the L7 metrics a fixed rule family reaches
when built on that predictor. (b) is the new view: a model with worse RMSE can give cheaper certified rules.

### 4.3 L3 Rules and specifications

**Rule DSL.** Rules are typed, small and printable. They are what gets certified, so they must be
inspectable by an engineer:

```
rule r17:
  when  q10(rul) < 15  or  (trend(EGT_margin, 20) < -0.4 and Fc == 3)
  do    inspect
  else  continue
```

Grammar: predicates over predictor quantiles, signal windows (`mean`, `trend`, `max` over k
steps), context `W`, combined with `and/or/not` and thresholds, mapped to one action. Rules are
stored as JSON ASTs with a content hash and **provenance** (who proposed it, from which memory
entries, which predictor version).

**Specifications** are written in signal temporal logic (STL) over an episode. The core safety spec:

```
φ_safe  :=  G ( rul_true ≤ k  →  O[0,h] (action ∈ {inspect, replace}) )
```

"Whenever the asset is within k cycles of failure, an alert was raised within the last h steps."
An episode **violates** φ if the robustness is negative. Utility specs (lost life, inspections per
asset) are scored, not required. Specs are plain text, parsed by `phmbench.specs`, monitored
offline with a small STL evaluator (no heavy dependency).

### 4.4 L4 Certifier

```python
class Certifier(Protocol):
    def certify(self, rule: Rule, spec: Spec, calib: list[Episode], eps: float, delta: float
                ) -> Certificate | Rejection: ...
```

A **certificate** is a stored object, not a log line:

| Field | Example |
|---|---|
| `rule_hash`, `spec`, `predictor_version` | `r17@a3f…`, `φ_safe(k=10,h=5)`, `lstm-q@91c…` |
| `eps`, `delta` | 0.05, 0.05 |
| `scope` | domain, fault modes, flight classes, operating envelope seen in calibration |
| `evidence` | n episodes, violations, upper bound on violation rate, calibration-set hash |
| `issued_at`, `revoked_at`, `revocation_reason` | stream positions |

**Claim:** for assets exchangeable with the calibration pool, P(violation rate > ε) ≤ δ.

Baselines: Clopper–Pearson binomial bound; conformal risk control; **weighted** conformal
(likelihood-ratio weights) for covariate and policy-induced shift.

### 4.5 L5 Monitor

```python
class Monitor(Protocol):
    def start(self, cert: Certificate) -> None: ...
    def update(self, outcome: EpisodeOutcome | StepScore) -> MonitorState: ...   # .revoke: bool
```

It watches deployment outcomes (episode violations, plus per-step conformity scores so it doesn't
have to wait for failures) and decides when to revoke. Baselines: never revoke, periodic
re-certification, CUSUM, ADWIN. Reference method: a **conformal test martingale**, which is
anytime-valid, so checking after every asset does not inflate false revocations.

### 4.6 L6 Proposer

```python
class Proposer(Protocol):
    def propose(self, context: ProposalContext, memory: RuleMemory, budget: int) -> list[Rule]: ...
```

`ProposalContext` holds the revoked certificate, its revocation reason, recent data summaries and
the spec. `RuleMemory` is the episodic store of all past certificates (rule, scope, how long it
lived, why it died). Baselines: threshold grid search, decision-tree distillation, RL policy
distilled into the DSL. Reference method: a small open-weight LLM proposing DSL rules with the
memory as retrieval context, filtered by the certifier. The **budget** counts certifier calls, so
proposers are compared at equal verification cost.

### 4.7 L7 Metrics

| Family | Metric | Definition |
|---|---|---|
| **Safety** | Guarantee validity | fraction of certificate lifetimes whose realised violation rate ≤ ε (target ≥ 1−δ) |
| | Silent exposure | violations that occur while a certificate is valid *after* a true change point |
| **Detection** | Revocation delay | assets (and life steps) from a true change point to revocation |
| | False revocation rate | revocations per 1,000 assets on no-shift streams |
| **Utility** | Fleet cost | Σ failure cost + inspection cost + lost useful life + downtime |
| | Certified uptime | fraction of the stream operated under a valid certificate |
| **Recovery** | Time to re-certify | assets from revocation to the next issued certificate |
| | Proposal efficiency | certifier calls (and GPU-seconds) per issued certificate |
| **Rule quality** | Size, depth | DSL node count, distinct signals used |
| **Predictor** | RMSE, NASA score, interval coverage | secondary, Track P |

**Headline score per track:** the Pareto front of *fleet cost* vs *silent exposure*, plus one
scalar for the leaderboard: fleet cost with a fixed penalty for every certificate lifetime that
broke its claim. Costs use published per-domain cost tables (part of the scenario spec) so numbers
are comparable.

### 4.8 L8 Orchestrator and tracks

Runs are YAML configs (`domain, tier, scenario, predictor, proposer, certifier, monitor, seed,
costs`) → a run directory with every certificate, revocation, rule and metric as JSON/Parquet.
A plug-in registry (`@register("monitor", "cusum")`) lets a new method join without touching core code.

| Track | Question | Uses |
|---|---|---|
| **P** Prediction | which predictor gives the cheapest certified decisions? | L2 + fixed rules |
| **C** Certification (no drift) | can you certify a rule at ε with low cost? | L3–L4 |
| **D** Drift & revocation | do you revoke quickly without false alarms? | L4–L5, known change points |
| **L** Full lifecycle | certify → monitor → revoke → re-synthesise → re-certify | all |
| **I** Policy-induced shift | does the guarantee survive your own actions? | Tier I |
| **X** Cross-domain | does a method tuned on engines work on batteries unchanged? | all domains |

## 5. The lifecycle loop (Track L)

```
calibration pool ──► proposer ──► rules ──► certifier ──► certificate ──┐
        ▲                ▲                                              │
        │                └──── memory (past certificates + reasons) ◄───┤
        │                                                               ▼
        └──────── recent assets ◄── revoke ◄── monitor ◄── deploy over stream
```

1. Proposer drafts rules → certifier issues the best certificate (lowest expected cost that passes).
2. Deploy: each new asset runs under the certified rule; outcomes go to the monitor.
3. On revocation, fall back to a conservative **safe default rule** (always defined per domain, e.g. a
   fixed early-replacement age), store the dead certificate in memory, re-calibrate on recent assets,
   and ask the proposer again.
4. Metrics are computed from the full log after the stream ends.

The safe default makes "revoked" an operational state, not a crash. It also gives the theorem its
shape: *with probability ≥ 1−δ, at every point the fleet either runs a rule whose violation rate is
≤ ε, or the certificate is revoked within a bounded delay.*

## 6. Package layout

```
phmbench/
  data/        exists: fetch, ncmapss_prep, severson_prep, dashlink_prep; + schema.py, adapters
  scenarios/   stream builders, frozen scenario files (+ hashes)
  env/         replay env (Tier R), surrogate twin (Tier S), interventional models (Tier I)
  predict/     Predictor protocol, model zoo, conformal wrappers
  rules/       DSL grammar, parser, JSON AST, evaluator, hashing
  specs/       STL parser + offline robustness evaluator
  certify/     Certificate object, binomial / conformal / weighted certifiers
  monitor/     static, periodic, CUSUM, ADWIN, conformal test martingale
  propose/     grid, tree, RL-distill, LLM proposer, RuleMemory
  metrics/     §4.7 metrics, Pareto, leaderboard scalar
  run/         YAML configs, registry, orchestrator, CLI
docs/  tests/  notebooks/ (generated)
```

## 7. Build order (what the IJCAI paper needs first)

| Step | Delivers | Unblocks |
|---|---|---|
| 1 | `schema.py` + adapters for N-CMAPSS, C-MAPSS, Severson | everything |
| 2 | Tier R replay env + φ_safe evaluator + rule DSL | Tracks C, D on real data |
| 3 | Binomial / conformal certifiers + certificate store | Track C |
| 4 | Scenario streams with change points (Fc, fault-mode, batch) | Track D |
| 5 | Monitors: static, CUSUM, ADWIN, conformal martingale | Track D results + theorem experiments |
| 6 | Proposers: grid, tree, then LLM + memory | Track L |
| 7 | Surrogate twin (Tier S) + fidelity report | large-n certification, Track I |
| 8 | Predictor zoo (Track P), cross-domain (Track X) | full paper tables |

Steps 1–5 give a complete, publishable benchmark core on real data alone. Steps 6–8 add the
reference method and the scale.

## 8. Open design questions

1. **Exchangeability unit.** Certificates count *assets*, so samples are small on real data. Step-level
   scores feed the monitor, but certification stays asset-level unless a block-dependence bound is proven.
2. **Twin fidelity bar.** What surrogate error on held-out units is enough to trust Tier S? Proposal:
   the predictor zoo ranks the same on Tier S as on Tier R (rank correlation ≥ 0.8).
3. **Cost tables.** Use published ratios (failure ≫ maintenance ≫ inspection), with a sensitivity
   sweep, rather than one cost setting.
4. **PHM NA 2024** (real helicopter field data, snapshots without asset trajectories) fits Track C only,
   as a real-world sanity check of certificates on a threshold rule. Optional.
