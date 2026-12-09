# Pre-registered analysis plan for the final Track P runs

Written 2026-11-12 17:50, **before** any final run (results/final/, launched 17:34) had finished.
The analysis code (experiments/stats.py) implements exactly this plan; any deviation is logged in
DECISIONS.md with its reason.

## Data
results/final/track_p_{cmapss,ncmapss,severson}_s*.parquet. These are 20 seeds per (domain, shift).
- **Seed:** the seed fixes the calibration, stream and proposal split and the predictor fit. Every
  observation mode and monitor sees the same scenario (same `scenario_hash`).
- **Unit of analysis:** the seed (scenario). All comparisons are paired by seed.

Fixed settings:
- eps = 0.1, delta = 0.1, alpha = 0.05;
- explore_frac = 0.3, explore guard on, p_alarm = 0.5;
- n_post = 300 (C-MAPSS) and 150 (N-CMAPSS, Severson);
- detector = GRAPA mixture (D25).

## Primary hypotheses
**H1 (validity).** On the no-shift control, the false revocation rate is ≤ alpha.
- Measure: share of runs with false_revocations > 0, over all monitors, modes and proposers.
- Test: one-sided exact Clopper–Pearson 95% upper bound, compared with alpha.

**H2 (audits beat the teardown-free baselines).** Measure: violation rate.
- Harmful cells: every (shift, proposer) in which failures-only has a mean violation rate
  > eps + 0.02 under the betting monitor. This is decided from the failures-only rows only,
  before looking at audits.
- Hypothesis: in these cells, centered audits (ipcw-c-0.3) have a lower violation rate than
  (a) failures-only and (b) imputed.
- Test: paired sign-flip permutation test on the mean difference (100,000 flips, one-sided).
- Correction: Holm correction over all H2 tests jointly, at family-wise level 0.05.

**H3 (no free lunch, Theorem 7).** Reported, not tested: audit-induced failures
(post_change_failures) are > 0 whenever audits revoke. Mean and 95% bootstrap CI per cell.

## Secondary (reported with CIs, no claims of significance beyond the CI)
- **S1:** ours (ipcw-c-0.3) vs teardown oracle. Measure: the difference in violation rate, with
  a 95% paired bootstrap CI (10,000 resamples). Reported to show how much of the teardown
  benefit is recovered.
- **S2:** three-channel-b vs betting-only (the effect of label-free channels), paired by seed.
- **S3:** revoke-on-alarm (three-channel-b) vs verify-on-alarm (three-channel-v), paired by seed.
- **S4:** ipcw-c-strat vs ipcw-c-0.3.

Effect sizes are mean paired differences in violation-rate points, with 95% percentile bootstrap
CIs. No result is dropped: every cell is printed in REPORT.md.

## Simulation (Theorems 7–8)
- **Main grid:** experiments/price_of_evidence.py, 300 replications per cell.
- **Alpha sweep:** alpha ∈ {0.05, 1e-2, 1e-3, 1e-4, 1e-6}, mu1 ∈ {.25, .4}, p = .3.
- **Claims tested:**
  - (i) the mean failures of every valid detector are ≥ the bound, checked via the lower end of
    a 95% CI;
  - (ii) the ratio for our detector decreases in log(1/alpha) and is within 1.3 of the bound at
    alpha = 1e-6;
  - (iii) aGRAPA does not approach the bound (this motivated D25).
- **Disclosure:** (ii) and (iii) are informed by a 150-replication pilot run at 17:20 (GRAPA
  1.21–1.23, aGRAPA 1.66–1.86 at alpha = 1e-6). They are confirmatory replications, not blind
  tests. H1 and H2 on the real data are blind.

## Simulation amendment (2026-11-12 20:03, written before the paired runs finished)
- **Paired design.** Replicate r of a cell uses the same (V, A) stream for every detector
  (common random numbers), so each test is paired by replicate.
- **No truncation.** n_max is raised to 200,000 assets.
- **Replications.** 2,000 per main-grid cell; 1,000 per alpha-sweep and late-change cell.
- **Outputs.** Results go to results/sim/; analysis by experiments/sim_stats.py, written to
  results/SIM_STATS.md.
- **Tests.** Every test is a one-sided paired sign-flip permutation test on the mean difference
  in failures (100k flips), with Holm correction at FWER 0.05 within each family. Effect sizes are
  ratios of means with paired bootstrap 95% CIs.
- **Test families:**
  - **F1, superiority over practical detectors:** ours < plain IPCW betting and ours <
    Shiryaev–Roberts, for mu1 ∈ {.15, .2, .25, .3, .4, .5} × p ∈ {.1, .3} (24 tests).
  - **F2, GRAPA vs aGRAPA (ablation):** ours < aGRAPA on the same 12 cells plus the 10 alpha-sweep
    cells (22 tests). Every cell is reported, including two-sided p-values for any cell that does
    not reach significance.
  - **F3, gap closes:** ratio(alpha = 1e-6) < ratio(alpha = .05) for mu1 ∈ {.25, .4} (2 tests;
    an unpaired bootstrap, since the alpha cells use different streams).
  - **F4, late change:**
    - ours (horizon H) < SR (horizon H) for every nu (5 tests);
    - ours (anytime) < running-only for nu ∈ {100, 500, 2000, 8000} (4 tests);
    - ours (anytime) < no-starts for nu ∈ {500, 2000, 8000} (3 tests).
- **Validity (no test, reported for every detector):**
  - false-alarm rate with its Clopper–Pearson upper bound;
  - detection rate with its Clopper–Pearson lower bound;
  - mean failures / Theorem 7 bound, with a CI.

## Amendment 2: stronger baselines and the final detector (D28) (2026-11-13 00:01, before any F5 run)
- **Detector.** Ours = 1/2 EWMA-GRAPA + 1/2 geometric lambda-mixture e-detector, with equal
  weights and no tuned knob (phmbench BettingClaimDetector, method="hybrid").
- **Pilot disclosure.** The design was chosen in pilots (seeds 21–33, 200–300 reps each)
  covering the worst-case ratio to the best detector per cell. The confirmatory runs use fresh
  seeds (11, 13).
- **Experiment.** experiments/strong_baselines.py, common random numbers.
  - Cells: change at 0 with mu1 ∈ {.15, .2, .25, .3, .4, .5} × p ∈ {.1, .3} (12 cells), plus late
    change nu ∈ {0, 100, 500, 2000, 8000} with mu0 = .05, mu1 = .25, p = .3 (5 cells); 1,000
    replicates each.
  - Baselines:
    - ONS betting (centered);
    - mixture e-process (centered);
    - SR e-detector (centered, horizon H);
    - SR grid (plain IPCW, horizon H);
    - plain-IPCW GRAPA;
    - GLR-CUSUM on audits (MC-calibrated, horizon H).
  - Reference only: oracle CUSUM (knows mu1).
  - Ablations (reported, not tested):
    - aGRAPA;
    - previous design D25;
    - running GRAPA;
    - EWMA-GRAPA alone (late cells only).
- **F5a, primary (uniform near-optimality):**
  - Competitive ratio R(D) = max over the 17 cells of mean failures(D) / the smallest mean
    failures among all non-oracle detectors in that cell (ablations included).
  - Claim: R(ours) < R(B) for each of the 6 baselines.
  - Test: paired bootstrap over replicates (10,000 resamples, all detectors resampled jointly
    within each cell); p = share of resamples with R(ours) >= R(B); Holm over the 6 baselines.
- **F5b, secondary (per cell):** ours (anytime) vs each baseline in each cell, as a two-sided paired
  sign-flip test with Holm over all 6 × 17 tests. Wins, ties and losses are all reported.
- **F3 (repeat):** the alpha sweep with the new detector, same test as before.
- **Supersedes:** the earlier F1, F2 and F4 results (previous detector), which are kept in
  results/SIM_STATS.md and DECISIONS D27.
- **Real data:** H1 and H2 are re-run with the new detector (results/final2). The analysis is
  unchanged.
