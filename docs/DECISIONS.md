# Design decisions log

Short entries, newest last. Each says what was decided, why, and what evidence supports it.

### D1 Data schema: a Fleet = `assets` table + `steps` table (2026-11-11)
Plain Parquet tables with role prefixes `w.` (context), `x.` (observable), `h.` (hidden truth).
RUL is never stored (always `eol - t`), so it cannot disagree with eol. Chosen for durability:
any language/tool can read it in 10 years. Validated invariants on load.

### D2 Severson curation follows the original authors (2026-11-11)
Drop b1 c8,10,12,13,22 (never reach 80%) and b3 c2,23,32,37,42,43 (noisy channels); glue batch-2
cells 7,8,9,15,16 onto batch-1 cells 0..4 (+662, 981, 1060, 208, 482 cycles) → the standard 124
cells. Three policy strings are truncated *in the source file* (raw `policy` field agrees, checked
remotely): repaired explicitly and recorded in `fleet.notes`. eol = first cycle below 0.88 Ah:
verified equal to the source `cycle_life` on all 43 batch-2 cells.

### D3 Rules can never read hidden truth (2026-11-11)
The DSL parser rejects `h.*`. All window functions are trailing, so rules are causal by
construction (tested by perturbing the future).

### D4 Utility = renewal-reward cost per operating cycle (2026-11-11)
Standard in maintenance theory; penalises early replacement through replacement frequency, so no
arbitrary "lost life" weight. Default costs: replace 1, failure 10, inspect 0.02 (sweep later).

### D5 Safety spec `G (rul <= k -> O replace)`; holds iff robustness > 0 (2026-11-11)
Means "replaced with at least k cycles left". Quantitative STL semantics, weak G / strong F at
trace end. Unbounded windows run in O(n) (tested against brute force).

### D6 Certificates are PAC (Clopper-Pearson) with selection correction (2026-11-11)
Picking the best of m candidates on calibration data breaks naive guarantees, so certification is
Learn-then-Test: fixed-sequence over candidates ordered conservative→aggressive (no correction
needed), Bonferroni otherwise. Certificates store scope + operating envelope.

### D7 Two-channel revocation (core method contribution) (2026-11-11)
* Claim channel: Shiryaev-Roberts e-detector over a λ-grid; threshold H/α gives
  P(false revocation within H outcomes) ≤ α and delay ≈ log(HG/α)/KL(p‖ε) **independent of the
  change time**. Evidence (400 sims, ε=0.1): false 3.0% (≤5%); delay 46 vs 44 outcomes for change at
  100 vs 600. Plain mixture e-process: delay grows (97 at 100); jumper variant: 54→87.
* Assumption channel: conformal test martingale (Simple Jumper) on early-life signatures,
  Mahalanobis/Ledoit-Wolf score. Null revocation 3% (≤5%); detects a 1-σ shift in ~23 assets.
* Naive monitors are invalid: repeated window binomial test 55% and CUSUM 73% false revocations
  at the ε boundary over 300 outcomes.
* Real data (C-MAPSS, age rules, ε=δ=0.1): FD001→FD003 (harmless) claim channel silent,
  assumption channel revokes (cost of conservatism); FD001→FD002 never/claim keep a rule with 2
  silent violations, two-channel revokes after 17 assets and re-certifies with 0 violations.

### D8 Fleet-wide directive on revocation (2026-11-11)
On revocation, in-service assets under the revoked certificate switch to the safe default from that
moment. Synthetic harmful shift: silent exposure 26→19, cost/cycle −25%, same delay.

### D9 Labels by teardown (benchmark assumption) (2026-11-11)
When an episode ends, the true RUL at replacement is revealed (overhaul inspection). Needed to
re-certify after revocation. A censoring-aware variant is an open question.

## Open problems found so far
1. **Safe default is not shift-proof.** Age fallback from pre-shift lives can be unsafe after a
   shift to shorter lives (seen in the synthetic A→B test). Options: adaptive fallback from recent
   outcomes, or condition-based fallback on a predictor's lower quantile.
2. **Assumption channel fires on harmless drift** (FD003). Possible fix: weight the signature
   score by its relevance to the violation (supervised score) while keeping validity.
3. Asset-level exchangeability ⇒ small n on real data (59 clean assets for ε=δ=0.05): motivates
   Tier S (surrogate twin) for large-n studies.

### D10 Certificate validity on real data (Track C, 2026-11-11)
300 random splits × {C-MAPSS FD001–FD004, PHM08}, 40 age candidates, n_cal = 30, ε = δ = 0.1.
Share of issued certificates whose held-out violation rate exceeds ε: **ours 3.3–7.0% (≤ δ)**;
naive "empirical calibration rate ≤ ε" 14–34% (invalid) and *more costly* (aggressive picks fail);
Bonferroni (δ/m) never issues at n = 30. For monotone families naive-CP equals fixed-sequence; they
differ for non-monotone (e.g. LLM) candidate sets, where only fixed-sequence/Bonferroni are valid.
`experiments/track_c.py`, `results/track_c.parquet`.

### D11 In-order evidence release (2026-11-11)
Outcomes complete in an order correlated with the outcome (early replacements safe, late endings
violate), so the lifecycle feeds monitors in entry order (`release`). Required by Theorem 2.

### D12 Assumption-channel signature: all features by default, rule-aware as ablation (2026-11-11)
Rule-aware signature = features the rule reads + varying w.*. C-MAPSS FD001→FD003, seed 1, two-channel:
age rule (harmless shift) all: needless revocation, cost .0098; rule-aware: no revocation, cost .0081.
Predictor-threshold rule (harmful: predictor trained on FD001's fault mode) all: revoked after 61 assets,
5 silent violations; rule-aware: 98 assets, 22 silent, viol .169. Raw sensors reveal a fault-mode change
before predicted RUL does, so **safety-first default = all**. Open problem: a signature that is both
specific and sensitive (e.g. include predictor residual features).

### D13 Track L on C-MAPSS, 5 seeds (2026-11-11) — `results/track_l_cmapss.parquet`, `results/REPORT.md`
Pre = FD001; ε = δ = 0.1, α = 0.05; directive on. Predictor-threshold (cbm-q10) rules, mean over seeds:
| shift | never: viol / silent | claim-only | CUSUM | two-channel: viol / silent / delay |
|---|---|---|---|---|
| FD003 fault mode | .339 / 43 | .160 / 19.8 | .129 / 15.8 | .071 / 8.2 / 71 |
| FD002 conditions | .422 / 53.8 | .132 / 16.2 | .082 / 9.6 | .009 / 0.6 / 19 |
| FD004 both | .414 / 52.8 | .122 / 14.8 | .099 / 11.8 | .011 / 0.8 / 19 |
No false revocations by any monitor on the no-shift streams (5 seeds). Age rules are robust to these
shifts (≤1.4% violation even when never revoked); the cost of conservatism for two-channel on them is
cost/cycle .0080→.0094–.0103. Condition rules are 37% cheaper with no shift (.0053 vs .0084) but are
the ones that need revocation: a stale predictor is where silent failures come from.

### D14 N-CMAPSS domains and the early-signature blind spot (2026-11-11) — `results/track_l_ncmapss*.parquet`
Data: 9 of 10 sub-datasets (DS08d-010 is corrupt in NASA's archive: 32 bytes short, root group
unreadable; recorded in MANIFEST "excluded"). 99 units, all run to failure, lives 48–100 flights.
Scaled settings: k = 5 flights, m = 10, arrival = 2, n_cal = 25 (≥ min_assets(0.1, 0.1) = 22).
* Track C (300 splits): ours P(claim false) = 8.0% (≤ δ); naive-empirical 22.7%.
* `ncmapss`: pre DS01/03/04/05/06/07 (65 units, mean life 81) → DS08 (all-component faults, 62) or DS02.
  `ncmapss-fc`: pre flight classes 1–2 → long flights Fc 3. 5 seeds, viol. rate, never → two-channel:
  | shift | age rule | cbm-q10 rule |
  |---|---|---|
  | DS08 | .358 → .152 (delay 49) | .112 → .112 (no revocation) |
  | DS02 | .038 → .002 | .002 → .002 |
  | Fc 3 | .160 → .030 (delay 25) | .025 → .008 |
  No false revocations. **Reverse of C-MAPSS: here age rules break** (DS08 lives are shorter), so
  neither rule family is safe everywhere — the case for monitored certificates, not a better rule.
* **Failure found:** on DS08 the assumption channel never fires; the invalid CUSUM does better
  (.068). Diagnosis: N-CMAPSS units fly healthy before an abrupt degradation onset, so the first-m
  signature barely differs (Mahalanobis AUC DS08 vs pre: .69 at age 10, .77 at age 30).
  The predictor's lower quantile p.q10 at age c separates far better (AUC .72 / .76 / .88 / .91 at
  c = 10 / 20 / 30 / 40) and is *directional* (only shorter predicted life counts).

### D15 Risk-directed assumption channel (RiskCTM) (2026-11-11)
A third channel: one-sided conformal test martingale on p.q10 read at age `risk_at`, only for assets
still in service then; the calibration bag uses the same rule and the same in-service filter, so
under exchangeability the p-values are uniform and Ville gives P(false revocation) ≤ α_risk.
One-sided Simple Jumper (bets only on small p), so harmless shifts toward longer predicted life
cannot revoke (tested: null false rate ≤ α; shift −1.5σ detected ≥ 90%, +1.5σ ≤ 10%).
`TwoChannel(..., risk_values=…)` = "three-channel": α split claim α/2, assumption α/4, risk α/4.
risk_at = 30 flights (N-CMAPSS), 60 cycles (C-MAPSS). Caveat: calibration assets were also used to
select the rule; the null-shift runs check that this selection does not inflate false revocations.

### D16 The channels are complementary; three-channel is the default (2026-11-11) — `results/track_l_*_risk.parquet`
5 seeds per domain, viol. rate (cost/cycle), no false revocations by any channel on any no-shift stream:
| scenario | two-channel | risk only | three-channel |
|---|---|---|---|
| N-CMAPSS DS08, cbm rule (fault mode, predictor sees it) | .112 | **.015** | .032 |
| N-CMAPSS DS08, age rule | .152 | .105 | .110 |
| C-MAPSS FD003, cbm rule (stale predictor hides the shift) | **.071** | .339 | .092 |
| C-MAPSS FD003, age rule (harmless shift) | .006 (.0094, needless revocation) | .003 (**.0080**, silent) | .003 (.0092) |
| C-MAPSS FD002/FD004, both rules | .005–.011 | .003–.011 | .005–.009 |
* The risk channel fixes the N-CMAPSS blind spot and stays silent on harmless drift (open problem 2),
  but it is blind when the predictor itself is stale (C-MAPSS FD003: its q10 does not drop).
* The generic signature channel covers exactly that case. Neither alone is safe everywhere; the
  three-channel union (α/2, α/4, α/4) is never far from the best channel: worst-case violation .110
  vs .339 (risk only) and .152 (two-channel). Default monitor → **three-channel**.
* Open: the risk channel's power depends on predictor quality; a predictor-free risk score
  (e.g. conformal on rule margin) is future work.

### D17 Core direction: the preventive censoring paradox (2026-11-11)
Without teardown labels a preventive rule hides its own margin violations (replaced early ⇒ true RUL
never seen). Test (3 seeds, no monitor, post-shift assets; share of violations that are hidden late
replacements rather than visible in-service failures):
| setting | viol. | hidden share |
|---|---|---|
| C-MAPSS cbm, k=10, FD002/FD004 | .57–.58 | .02 (visible failures: paradox absent) |
| C-MAPSS cbm, **k=20**, FD003 | **.297** | **1.00 (zero failures)** |
| N-CMAPSS DS08 age, k=10 | .478 | .85 |
| N-CMAPSS DS08 cbm, k=5 / 10 | .122 / .128 | .41 / 1.00 |
Finding: the more conservative the margin, the more completely decay is hidden. Thin margins turn
decay into visible failures (failure-only monitors suffice there, at the price of failures).
Plan (Gemini-assisted, verified): randomized audit delays at trigger (propensity p, predictable),
IPCW loss estimate, bounded-increment e-detector, censored recertification with partial
identification. Fix of a flaw in that plan: the emergency shield removes positivity exactly for
units about to fail, so **a shield abort counts as a near-miss**; the certified/monitored quantity is
V⁺ = violation or near-miss, estimated unbiasedly by IPCW. Citation audit: Bai, Fang & Chen (MDPI
Axioms 2026) not found → not cited; Lindon & Kallus 2603.25971, Davidov et al. ICLR'25, WATCH
(2505.04608), Conformal Policy Control (2603.02196), Giacobbe et al. 2610.19701 verified; add
Conformal Selective Acting (2605.20270).

### D18 Teardown-free observation implemented (2026-11-11) — `phmbench/censor/`, `tests/test_censor.py`
`AuditDesign(mode=teardown|ipcw|failures|imputed, p, p_border/border, shield_feature, k_crit)`;
`run_lifecycle(..., observation=design, margin=k)`. The ClaimDetector needs no change: its bets
1 + λ(L − ε), λ < 1/ε, stay non-negative for IPCW losses L ∈ [0, 1/p_min]. Recertification after a
revocation uses teardown-free upper bounds (V = 0 known iff the candidate triggers ≥ k−1 steps before
the observed replacement; failures reveal end of life) with `choose="last"`.
Synthetic hidden-shift fleet (k = 30, 3 seeds): failures-only and imputed monitors never revoke
(violation .80, silent 120/120, zero failures: the paradox); audits p = .3 revoke after 37–62 assets
(violation .06–.23) at a price of 4–7 audit-induced in-service failures; teardown oracle 36 assets.
**Open (FM3 confirmed):** censored recertification never succeeds: the safe default replaces early,
so later-triggering candidates have unknown outcomes. Next: audits under the safe default (bounded
exploration beyond its trigger) and the predictor shield on real data to turn failures into near-misses.

### D19 Track P on C-MAPSS (k = 20, 5 seeds) — `results/track_p_cmapss.parquet`
* Validity: 0 false revocations in all 240 lifecycles.
* Paradox confirmed: FD003 + cbm rule, outcome monitor: failures-only and imputed are blind
  (violation .206, zero failures, no revocation). Audits: stratified .175, p=.1 .195 vs teardown
  oracle .172, i.e. **audits recover the oracle**, but the oracle itself is slow (revocation ~120–133
  assets after the change): outcome delay (~200 cycles per engine), not censoring, is the bottleneck
  of any outcome monitor. Price: 3–11 audit failures per 100 post-shift engines.
* Label-free channels carry detection without teardown: three-channel revokes after ~21 (FD002/FD004)
  and ~74–90 (FD003) assets in every observation mode; FD003 cbm violation .098–.103 vs .077 oracle.
* **Flaw found:** after a revocation, teardown-free recertification explores 30 assets with
  run-to-shield, but the shield uses the predictor that was just revoked (stale after the shift), so it
  rarely fires: ~30 explored engines fail (post-change failures 29.6 in FD002/FD004), recertification
  still fails, and on FD002/FD004 the revoked cbm rule was in fact safe (violation .000) → needless
  revocation + destructive exploration. Fix: exploration must not trust the revoked predictor —
  safe incremental exploration (ascending age ladder from the safe default, extending only beyond
  ages where earlier explored assets were seen to survive with margin), and early-reporting audits.

### D20 Fix 1: safe age-ladder exploration (2026-11-11)
Recertification exploration no longer trusts the revoked predictor. Explored assets are kept to a
horizon h on an ascending ladder: h starts at safe-default age + step (step = k), climbs one step only
after `ladder_confirm` = 3 explored assets survived the current horizon, and freezes at
(failure age − k) after any failure; disjoint batches of n_recal ended explored assets are used for
each recertification attempt. Synthetic (3 seeds): confirm 1 → 3 failures per run; confirm 3 → **0**,
recertification still succeeds. C-MAPSS (2 seeds, three-channel, before confirm=3): exploration
failures FD002/FD004 ~30 → **0**, recertification now succeeds (2 certificates), cost/cycle .009 vs
.010–.011 for the teardown oracle. Remaining: audit-induced failures on FD003 (9.5/100) because the
shield uses the stale predictor → next fix: predictor-free shield.
Battery Track L (5 seeds): shorter-life batch, age rule: never .621 → three-channel .115, risk .087;
cbm rules robust (.019); 0 false revocations.

### D21 Predictor-free envelope shield: built, rejected as a sharp shield (2026-11-11) — `phmbench/censor/shield.py`
Idea: stop audits on raw, self-baselined sensors (per-regime own baseline; ridge on context for
continuous contexts) at the level training engines reached k_crit steps before failure. Diagnostic
(C-MAPSS): the self-baseline transfers across shifts (violating audits stopped: FD002 0 → .74,
FD003 .51 → .86), but calibration shows the firing time is not sharp: median RUL at first fire
40–170 cycles or never fires (45–88% of engines) on the shifted subsets, for every (q, frac). In the
lifecycle it fired on every unit (V⁺ = 1) → 4 false revocations. Kept as an option, off by default.
**Insight (for the theory):** a sharp shield *is* an RUL predictor, so it cannot stay sharp after the
shift that made the predictor stale. Hence each observed violation in an audit tends to cost a
failure, and the number of violations a detector must observe is bounded below (≈ log(H/α) / KL
growth): audit-induced failures are a *price of evidence* that the audit rate p moves in time
(delay) but not in count. Next: formalize this lower bound, and minimize failures per unit of
evidence (allocation), rather than chase a perfect shield.

## D22 (2026-11-12) Price of evidence made exact; claim detector fixed twice
* Crash: a recertified rule that replaces nearly every calibration asset before the risk
  checkpoint left < 5 risk values and RiskCTM refused to start. TwoChannel now drops the risk channel
  in that case (its stream assets would give no risk evidence either) and keeps the alpha for the
  assumption channel. Track P gained `--resume`, `--n-post`, `--shifts`.
* Partial C-MAPSS v2 (3 seeds, FD003, cbm rule, SR claim monitor): violation rate failures-only .228
  = imputed .228, audits .210, teardown .177; even teardown needs ~125 assets to revoke. Diagnosis:
  the SR threshold H/alpha = 20000 costs log H = 6.9 extra nats, and plain IPCW bleeds capital on
  every unaudited asset. Not a flaw of audits, a flaw of the detector.
* Fix 1, `BettingClaimDetector`: test martingale from issuance, predictable aGRAPA-style plug-in
  bet, threshold 1/alpha, anytime guarantee (stronger than SR's horizon-H). Bet is 0 while the
  running estimate <= eps, so long quiet periods cost nothing (the jumper e-process, by contrast,
  lost most power after 200 quiet outcomes). Faster than SR in every simulated case.
* Fix 2, centered IPCW (`AuditDesign(center=eps)`): Z = A (V+ - eps)/p, unaudited assets give factor
  1. Valid for any predictable propensity; its growth rate equals p KL (the information bound) for
  constant p, while plain IPCW loses 9-17 %. Delay -12..-22 %, failures -10..-20 % in simulation.
* Theorem 7 (THEORY.md): E[audit failures before detection] >= (1-r) mu1 d(1-beta, alpha)/KL(mu1||eps),
  independent of the audit rate. Theorem 8: centered betting attains it up to 1 + o(1). Simulation
  confirms "p sets the delay, not the price": 15-16 failures at mu1 = .25 for p = .1 and p = .3.
  This turns the "audits cause failures" weakness into the paper's lower bound: the failures are
  unavoidable for *any* teardown-free method, and ours pays the minimum.
* Runs launched: C-MAPSS FD003 + none, n_post = 300 (bootstrapped units, stream long enough for the
  outcome channel), monitors claim / betting / three-channel-b, plain and centered IPCW.
* C-MAPSS v2 complete (5 seeds, 480 runs, SR detector, n_post = 100): 0 false revocations; exploration
  failures 0 in every scenario (ladder fix holds); FD002/FD004 three-channel revokes on harmless drift
  but explores and recertifies with 0 failures. FD003 cbm claim: failures .206 = imputed .206,
  audits .175-.195, teardown .172 (stream too short for the SR outcome channel).
* Long stream (n_post = 300), centered IPCW + BettingClaimDetector, FD003 cbm: p = .3 -> .120,
  strat -> .115 (revoked 5/5, recertified), three-channel-b -> .041; no-shift control: 0 revocations.
  Baselines on the same stream pending (results/track_p3_cmapss_long.parquet).
* KILL CHECK PASSED (2026-11-12, long FD003 stream, cbm rule, betting detector, 5 seeds, 480 runs,
  0 false revocations, 0 revocations on the no-shift control): failures-only = imputed = .236 and
  never revoke; audits .108-.132 and revoke in 5/5; teardown oracle .101. Audits close 82-95 % of
  the gap to the oracle (strat 95 %, centered p=.3 86 %). Betting detector beats SR for every mode
  (teardown .113 -> .101, strat .124 -> .108). Price: audit-induced failures 12-19 per 300 assets
  (Theorem 7 floor ~8 to first detection, plus audits under the new certificate). With the
  three-channel-b monitor every mode reaches .041 = teardown .042 at 1.4-5.2 failures: label-free
  channels revoke for free, and audits are what certify the claim. Caveat: post-shift stream
  bootstraps FD003's 100 units (3x reuse).
* Track P v3 (betting + centered): severson/ncmapss 0 false revocations (700 runs). N-CMAPSS DS08 age
  betting: failures .368 -> centered audits .288, teardown .162. Correction: the severson ".041"
  quoted before was the *operational* rate (explored assets excluded); overall it is .287. Cause:
  after revocation every asset is explored on a blind age ladder (320..470 vs short-batch life ~480,
  k = 50) that freezes only on failures, so explored cells use up the margin, and the 60-cell stream
  ends before 25 explored cells finish, so recertification never pays off.
* Fix A, `explore_frac` (explore a random fraction, the rest on the safe default): severson cbm
  three-channel-b .287 -> .181 (q = .5) -> .134 (q = .3); age .407 -> .247.
* Fix B, `explore_guard` (exploration also stops once q10 <= k; recert bounds unchanged since they
  need only the observed end): running on all domains (results/track_p3_*_g*.parquet).
* Still open: three-channel revokes a cbm rule that stayed good on batteries (betting alone .080):
  needless revocation by the label-free channels, now costing exploration margin.
* Fix B results (0 false revocations in all guarded runs). Severson cbm three-channel-b:
  .287 (explore all) -> .207 (guard, 0 explored failures) -> .104 (guard + explore_frac .3);
  age three-channel-b .407 -> .329 -> .207-.216. C-MAPSS FD003 long and N-CMAPSS: neutral to
  slightly better (.041 -> .039; .068 -> .065), no extra failures. Guard is now the default in
  track_p (--no-explore-guard to disable); explore_frac stays an ablation knob (1.0 vs .3).
* Remaining weaknesses: (1) severson/N-CMAPSS streams too short for recertification to complete
  (certificates_issued = 1); (2) N-CMAPSS DS08 audits ~ imputation (.288 vs .292; predictor still
  informative there); (3) label-free channels needlessly revoke a still-good battery cbm rule
  (betting-only .080 vs three-channel-b .104).
* Verify-on-alarm (`TwoChannel(on_alarm="verify")` + `AuditDesign(p_alarm=...)`): a label-free alarm
  escalates the audit propensity of new triggers (predictable, Lemma 5 holds) instead of revoking;
  only the claim channel revokes and it gets the whole alpha. Monitor name in track_p:
  `three-channel-v`. Running vs revoke-on-alarm with longer streams (severson / N-CMAPSS
  n_post 150, C-MAPSS 300) and explore_frac 1.0 / 0.3: results/track_p4_*.parquet.
* Price-of-evidence figure (experiments/price_of_evidence.py -> results/price_of_evidence.png/.csv,
  200 reps): failures before revocation are flat in p (mu1 = .25: 17.5 / 15.9 / 16.3 for
  p = .1 / .3 / 1) while delay scales ~1/p (604 / 187 / 58 assets). Centered betting pays 1.6-2.6x
  the asymptotic bound (finite-alpha overhead at alpha = .05), plain IPCW 1.7-3.3x, SR grid
  2.0-6.3x. Caption note: at mu1 = .15 not all runs detect within 6000 assets (SR p = .3: 75 %).

## D23 (2026-11-12): long streams + verify-on-alarm (track_p4, 5 seeds, guard on)

Files: results/track_p4_{cmapss,ncmapss,severson}_q{0.3,1.0}.parquet (2,100 runs). Tables in
results/REPORT.md (generated). Violation rates below are overall (explored assets included).

* Validity: 0 false revocations and 0 revocations on the no-shift control in all 2,100 runs
  (and in every other Track P file: 0 / 5,092 runs overall).
* explore_frac 0.3 becomes the default. It is neutral on C-MAPSS and helps wherever the
  exploration ladder is blind. Severson age three-channel-b .453 -> .222; DS08 age centered
  audits .321 -> .171; DS08 cbm three-channel-b .278 -> .086.
* Weakness 2 is resolved by the longer stream. N-CMAPSS DS08, age, betting: failures-only
  .416, imputed .251, centered audits (p = .3) .171, teardown .076. Audits now clearly beat
  imputation (it was .288 vs .292 at n_post 60).
* Weakness 1 is only partly resolved. C-MAPSS recertifies (2.0 certificates, the same as
  teardown). Severson audits recertify 1.0-1.4 times vs teardown 2.0. N-CMAPSS recertifies
  even under teardown in 0 runs, so the limit there is the post-shift rule space and stream,
  not the missing labels. The paper states this as a scope limit.
* Verify vs revoke on alarm (Proposition 9 confirmed: neither dominates):
  - Severson cbm (the rule stayed good, the drift is benign): revoke .145 vs verify .079 vs
    betting-only .080. Verify removes the needless revocation (weakness 3).
  - C-MAPSS FD003 cbm (harmful shift): revoke .039 (= teardown .042) vs verify .105.
    The early label-free alarm is what makes the difference there.
  - The cost of p_alarm = 1: verify adds audit failures (C-MAPSS 12.0 -> 20.6; DS08 cbm
    4.6 -> 11.6) with no violation gain. A lower p_alarm is the obvious knob (open).
* Recommended default in the paper: revoke-on-alarm (three-channel-b) for safety-critical
  fleets. Verify-on-alarm is the option when false alarms are costly. Report both.
* Strat audits (p .05, border .5) give no violation gain over p = .3 and pay more audit
  failures (C-MAPSS 19.2 vs 12.0). Consistent with Theorem 7: concentrating audits on
  borderline units raises mu1 among the audited, which is where the failures come from.

## D24 (2026-11-12): p_alarm 0.5 (track_p5, three-channel-v, 5 seeds, explore_frac 0.3)

* 0 false revocations. Halving the alarm audit rate cuts audit failures at about the same
  violation rate: C-MAPSS cbm 20.6 -> 14.6 failures (.105 -> .121); DS08 cbm 11.6 -> 6.8
  (.095 both); Severson cbm 1.8 -> 0.6 (.079 -> .080).
* Why this does not contradict Theorem 7: the bound counts failures *until detection*. Under
  verify, many alarms are never followed by a revocation, so the escalated audits keep failing
  with no detection to stop them. Their cost grows with p_alarm x the time spent alarmed.
* Verdict across the 5 harmful (shift, rule) cells: revoke-on-alarm has the lower violation rate
  in 4 of them. Verify wins only where the rule stayed good (Severson cbm .080 vs .145).
  Paper default: revoke-on-alarm. Verify-on-alarm with p_alarm 0.5 is the documented option
  for fleets where false alarms are costly (Prop 9).

## D25 (2026-11-12): hardening for review (theory fixes, GRAPA, statistics, reproducibility)

Prompted by a self-review of what a hostile reviewer would attack.

* **Theorem 8 was false for the detector used so far.** The aGRAPA plug-in
  λ = d/(v + d²) is only a second-order approximation of the Kelly bet, so its growth rate
  stays strictly below KL. With EWMA moments it also never converges. Pilot (150 reps, p = .3):
  aGRAPA stays at 1.66–1.86× the bound even at alpha = 1e-6.
  - Fix: exact GRAPA, i.e. argmax of the empirical log-wealth, solved by safeguarded Newton.
  - The monitored wealth is the average of a running and an EWMA (half-life 20) component.
    It stays valid and costs ≤ log 2 nats.
  - Result: the ratio falls to 1.21–1.23 at alpha = 1e-6. The oracle SPRT that knows mu1 is at
    1.03–1.04 there and at 1.18 at alpha = .05, so part of the gap at practical alpha is
    unavoidable for any detector.
  - New default: `BettingClaimDetector(method="grapa")`; aGRAPA is kept as an ablation.
    Tests: tests/test_grapa.py (Kelly identity, null validity, beats aGRAPA). 75 tests pass.
* **Theorem 7 restated.**
  - The beta > 0 form was ill-posed: if P1(T = inf) > 0, then E[N] = inf. The theorem now
    covers detectors that eventually revoke.
  - It is now an explicit minimax statement over a constructed (P0, P1) pair.
  - The proof is the one-line change of measure P0(T < inf) = E1[exp(-Λ_T)] ≥ exp(-E1[Λ_T]),
    which is exact for any alpha, not asymptotic.
  - Remark 4 (informative allocation) now states the direction of the effect: mu/KL(mu ‖ eps)
    is decreasing (checked numerically for eps in {.01, .05, .1, .2, .3}). Borderline-targeted
    audits raise the price, which explains S4.
* **Theorem 8(c)** now has a proof route:
  - follow-the-leader regret O(log n) on the strongly convex log-loss over audited steps
    (Hazan, Agarwal & Kale 2007);
  - plus log K for the mixture;
  - plus first passage of the likelihood-ratio walk.

  The feasibility condition is stated: mu1 ≤ eps + cap(1 − eps) = .55.
* **Theorem 5** now covers the betting detector (any predictable p, including escalation).
* **Late change.** The running GRAPA estimate is diluted by long pre-change data. This is
  measured in experiments/late_change.py (nu in {0, 100, 500, 2000}), not assumed.
* **LightGBM** now runs with n_jobs = 1, deterministic = True and force_row_wise. Reasons:
  - 10 parallel processes × 16 threads were thrashing (about 35 min per scenario);
  - multi-threaded float sums can depend on the thread count.
* **Statistics.**
  - docs/PREREGISTRATION.md was written before any final run finished.
  - experiments/stats.py runs paired sign-flip permutation tests with Holm correction, paired
    bootstrap CIs and Clopper–Pearson validity bounds.
  - Seeds go from 5 to 20 per (domain, shift), on all shifts: C-MAPSS FD002/FD003/FD004,
    N-CMAPSS DS02/DS08, Severson.
  - Settings: p_alarm .5, explore_frac .3, GRAPA (results/final/).
  - With 5 seeds the smallest attainable permutation p-value is 1/32, which can never pass Holm.
* **Reproducibility:** REPRODUCE.md, requirements-lock.txt, tools/provenance.py (code, data,
  environment and result SHA-256; a determinism check).
* **Literature:** docs/RELATED_WORK.md (all 7 planned citations verified). Closest:
  Giacobbe et al. 2610.19701; the mirror image is apple tasting.
* **Addendum, late change.** Late-change pilot (200 reps, mu0 = .05, mu1 = .25, p = .3), failures
  after the change:

  | change after nu assets | 0 | 2000 | 8000 |
  |---|---|---|---|
  | 2-component mixture | 13.5 | 31.1 | 67.5 |
  | mixture + change-detection starts | 13.0 | 28.4 | 45.5 |
  | SR grid (horizon-only guarantee) | 37.5 | 37.7 | 37.6 |

  - Starts are now the default (`starts=True`).
  - The cost that grows with nu is the price of an anytime (no-horizon) guarantee.
  - The `horizon=H` variant gives the same guarantee type as SR, for a like-for-like comparison.
* **Final runs relaunched at 18:26** with the final detector, so that every reported number
  comes from one detector: results/final (20 seeds), price_of_evidence (main and alpha
  sweep), late_change.

## D26: paired, untruncated, pre-registered simulation statistics (2026-11-12 20:10)
- **Two weaknesses in the earlier simulation tables:**
  - (a) a 6k-asset cap left 5% of our p = .1 runs undetected. That is a truncation artifact:
    Theorem 8 gives detection with probability 1.
  - (b) detectors were compared on independent streams, by unpaired means, which left the
    near-boundary cell (mu1 = .15) at "68 vs 67" with no test at all.
- **Fixes:**
  - common random numbers, so replicate r gets the same (V, A) stream for every detector;
  - n_max = 200k;
  - 2,000 replications per main cell; 1,000 per alpha-sweep and late-change cell;
  - test families F1–F4 pre-registered in docs/PREREGISTRATION.md (simulation amendment) before
    any paired result existed;
  - experiments/sim_stats.py writes results/SIM_STATS.md (Holm within each family, paired
    bootstrap CIs, Clopper–Pearson detection and false-alarm bounds).
- **Reporting:** every cell is reported whatever its outcome.
- **Outputs:** results/sim/.

## D27: final results (2026-11-12 22:00)
- **Real data** (results/STATS.md, 20 seeds):
  - H1: 0 false revocations in 5,400 runs (95% CP upper bound 0.0006).
  - H2: 5 of 8 tests significant after Holm. Audits beat failures-only in 3 of 4 harmful cells and
    imputation in 2 of 4. Not significant: DS08 cbm-q10 (a borderline-harmful cell, .136) and
    Severson age vs imputed (imputed .205 vs audits .231).
  - **Exploratory (not pre-registered):**
    - Imputation equals failures-only on every predictor-driven (cbm) cell: the predictor cannot
      flag its own errors.
    - Worst-case excess over teardown: audits +.131, imputed +.161, failures +.629.
    - S4: borderline-targeted audits are worse (Severson .317 vs .231), as Remark 4 predicts.
- **Simulations** (results/SIM_STATS.md): 60 of 60 pre-registered paired tests significant after Holm.
  - F1 24/24: 10–76% fewer failures than plain IPCW or SR.
  - F2 22/22: 4–36% fewer failures than aGRAPA.
  - F3 2/2: the ratio to the bound goes from 1.68 to 1.23 (mu1 = .25) and from 1.75 to 1.20 (mu1 = .4).
  - F4 12/12.
  - Detection rate 1.000 for every detector. Late-change false alarms ≤ 0.2%.
- **Reproducibility:**
  - determinism check: identical across runs;
  - results/final/PROVENANCE.json: code digest f4f911735986;
  - 76/76 tests pass (pytest needs --basetemp inside the sandbox).

## D28: stronger baselines; hybrid detector (2026-11-13 00:05)
- **Trigger.** "Do we win on stronger baselines?" Pilots (seeds 21–33) said no for the D25
  detector: lambda-mixtures, ONS and an anytime mixture e-detector beat it in some cells. Its
  worst-case ratio to the per-cell best was 1.48.
- **Finding.** No detector wins every cell: a mixture cannot beat each of its parts on that part's
  home ground.
  - EWMA-type bettors win early and moderate changes.
  - Geometric lambda-mixture e-detectors win immediate and very late changes.
- **Decision.** Ours becomes 1/2 EWMA-GRAPA + 1/2 geometric lambda-mixture e-detector
  (method="hybrid", now the default).
  - Pilot worst-case ratio: 1.19, the best of all candidates; ONS 1.33, mixture e-detector 1.36,
    D25 1.48.
  - Weights 0.25–0.5 were indistinguishable, so equal weights (no tuning).
  - Valid as an average of test supermartingales.
- **Primary claim.** Changed to uniform near-optimality (F5a competitive ratio) against 6 published
  baselines, including a calibrated GLR-CUSUM. Per-cell wins, ties and losses are all reported (F5b).
- **Reruns.** Simulations go to results/sim2 (strong_baselines.py, alpha sweep); real data to
  results/final2.
- **Plain-IPCW baseline.** It uses GRAPA, because the hybrid grid is mis-scaled for the
  uncentered loss: no straw man.
- **Theory to update.** Theorem 8 must cover the hybrid. The mixture part gives
  ratio -> 1/(1 - delta_grid) as alpha -> 0, and the EWMA part costs <= log 2 nats.

## D29: F5 and F3-repeat results for the hybrid detector (2026-11-13 02:40)
- **Analysis fix (before reading per-cell results).** The late nu=0 cell and the change-at-0 cell
  (mu1 = .25, p = .3) had the same name and were merged by pivot_table, giving 16 cells.
  Cells are now keyed by setting, giving the pre-registered 17 cells and 102 tests.
- **F5a (primary), 6/6 significant (Holm p = 6e-4 each).** Ours (anytime) has worst-case
  ratio R = 1.650 [1.625, 1.680].

  | Detector | R |
  |---|---|
  | plain IPCW | 2.222 |
  | GLR-CUSUM | 2.484 |
  | ONS | 2.651 |
  | SR centered | 2.711 |
  | mixture e-process | 20.30 |
  | SR plain | 24.29 |

  Ours (horizon H) has R = 1.628, also below every baseline.
- **F5b (secondary): 78 wins, 9 ties, 15 losses out of 102.**
  - Losses to the linear mixture e-process (9) are all immediate changes of mu1 >= .25, by
    3–27%. On late changes it is 3–12x worse.
  - Losses to horizon-H detectors (SR, GLR) are at nu = 2000 and 8000, by 17% and 65%. This is
    the anytime price: those detectors know H and pay nothing for validity beyond it. Ours
    (horizon H) is at 23.2 and 25.3 there, vs 23.7 and 23.9.
  - 1 loss to ONS (nu = 100, 14%).
  - Plain IPCW: 17/17 wins.
  - These are reported as scope conditions predicted by the theory (a mixture cannot beat each
    of its parts on that part's home ground). They are not hidden.
- **Validity.** Detection 1.000 for every detector except SR plain (0.9996). Late-change false
  alarms are ≤ 13/4000 for every detector; ours: 5.
- **F3 repeat: 2/2.** The ratio to the Theorem 7 bound falls monotonically from 1.44 to 1.17
  (mu1 = .25) and from 1.60 to 1.17 (mu1 = .4) as alpha goes from .05 to 1e-6.
  It is now closer to the bound than the D25 detector (1.23 and 1.20).
- **No further detector changes.** Any new design would need a new pre-registration and fresh
  seeds.

## D30: real-data results for the hybrid detector (2026-11-13 03:35)
- **Source.** results/final2: 20 seeds per (domain, shift), 5,400 runs. Statistics in
  results/STATS_final2.md.
- **H1.** 0/5400 false revocations (CP upper bound .0006). 0/1800 revocations of any kind on the
  no-shift control.
- **H2: 5/8 significant (Holm)**, the same cells as D27.

  | Cell | Audits | Failures-only | Imputed |
  |---|---|---|---|
  | C-MAPSS FD003 cbm | .095 | .228 | .228 |
  | DS08 age | .154 | .406 | .224 |
  | Severson age | .233 | .729 | — |

  - Not significant: DS08 cbm (−.013, Holm p = .18; a small effect at a cell near the harmful
    threshold).
  - Not significant: Severson age vs imputed. Imputation is better (.202 vs .233), because the
    capacity predictor stays valid under this shift. This is the theory-predicted scope condition:
    imputation is safe exactly when the predictor is still valid after the shift.
- **No change from D25.** Every value is within .004 of D27. Real-data outcomes are dominated by
  the audit design. The detector's advantage shows in the controlled simulations (F5).
- **Determinism.** tools/provenance.py determinism: identical across runs.

## D31: correction of the D30 "within .004" statement (2026-12-10)
- **Finding.** D30 says every value is within .004 of D27. That holds for the 12 violation rates
  that enter the eight H2 tests (largest change .0038), not for every cell: over all 270 cells the
  largest change is .0197 (stratified audits; results/FINAL_VS_FINAL2.md).
- **Change.** The paper now says "every violation rate in the H2 tests agrees within 0.004", and
  the statement is computed by experiments/compare_designs.py. No result changes.
