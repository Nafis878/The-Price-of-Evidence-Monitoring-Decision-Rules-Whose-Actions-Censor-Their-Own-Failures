# Theory: self-expiring certificates for maintenance rules

> **Numbering follows the paper** (IJCAI submission, `paper/main.tex`): Definitions 1–2, Proposition 3 (issuance),
> Theorems 4–8 and Proposition 9. Theorems 2–3 of Part I belong to the teardown setting and are not in the paper.
> The grid loss of Theorem 8 is called η (δ is the issuance confidence). Full proofs: `paper/appendix.tex`, Section A.

Notation matches the code: `phmbench.certify` (issuance), `phmbench.monitor` (revocation),
`phmbench.run.lifecycle` (deployment). Proofs are sketches at the level a paper appendix expands.

## Setting

* An **asset** Z is a whole life (trajectory + end of life). A **rule** r maps the asset's causal
  history to actions; replaying Z under r gives an episode and a **violation** V(r, Z) ∈ {0, 1}
  (spec robustness ≤ 0). For a population P, the violation probability is p_P(r) = P_{Z~P}(V(r,Z) = 1).
* **Proposal data** D_prop, **calibration data** D_cal = (Z^c_1..Z^c_n), and the **deployment stream**
  Z_1, Z_2, … (entry order). Candidates r_1, …, r_m are functions of D_prop only.
* **Change point** ν: Z_1..Z_{ν-1} ~ P_pre i.i.d. (the calibration population); from ν on, Z_i ~ P_post.
* **Evidence released to the monitor** (in-order release, `lifecycle.release`): the outcome V_i of
  the i-th asset covered by the certificate is released only after V_1..V_{i-1}; likewise the
  signature S_i (a fixed function of the first m steps of Z_i).

**Why in-order release matters.** Completion order is correlated with outcomes: assets replaced
early are safe, while the violations sit among the late endings. Releasing outcomes as they complete
gives the monitor a sequence that is *not* exchangeable even when nothing changes, and the
guarantees below would fail. Releasing in entry order costs at most one asset life of extra delay.

## Proposition 3 (issuance; PAC, selection-aware)

Let H_j : p_{P_pre}(r_j) > ε, with p-value π_j = P(Bin(n, ε) ≤ v_j) (exact Clopper–Pearson). The
certificate is issued for r̂ chosen among the rejected H_j: fixed-sequence (test r_1, r_2, … at level δ,
stop at the first non-rejection) or Bonferroni (level δ/m). Then

    P( a certificate is issued  and  p_{P_pre}(r̂) > ε ) ≤ δ.

*Proof.* Given D_prop the candidates are fixed and D_cal ~ P_pre^n independent, so each π_j is valid
(P(π_j ≤ u) ≤ u under H_j, by binomial monotonicity in p). Fixed-sequence and Bonferroni control the
family-wise error rate at δ (Learn-then-Test, Angelopoulos et al. 2025). Issuing a false
certificate requires rejecting a true H_j. ∎

*Remarks.* (i) n ≥ log δ / log(1−ε) is necessary to certify at all (`min_assets`): 59 for ε = δ = 0.05.
(ii) Calibration must not be used to propose (the orchestrator keeps them disjoint and records hashes).

## Theorem 2: no false revocation (Part I, teardown setting; not in the paper)

Fix horizon H. Suppose that while the certificate is active the covered assets are i.i.d. from some
P with p_P(r̂) ≤ ε (**claim true**). Then the claim channel (`ClaimDetector`, threshold H/α₁)
satisfies

    P( claim channel revokes within the first H released outcomes ) ≤ α₁.

If moreover the covered signatures S_1, S_2, … are exchangeable with the calibration bag
(**assumption true**, e.g. P = P_pre), the assumption channel (`AssumptionCTM`, threshold 1/α₂) satisfies
P(revoke ever) ≤ α₂, so the two-channel monitor revokes falsely with probability ≤ α₁ + α₂.

*Proof.* In-order release makes V_1, V_2, … i.i.d. Bernoulli(p), p ≤ ε. For λ ∈ [0, 1/ε),
E[1 + λ(V − ε)] = 1 + λ(p − ε) ≤ 1, so M^{(j,λ)}_t = Π_{i=j}^{t} (1 + λ(V_i − ε)) (and 1 for t < j) is a
non-negative supermartingale. The statistic is R̄_t = (1/G) Σ_λ Σ_{j ≤ t} M^{(j,λ)}_t ≤
S_t := (1/G) Σ_λ Σ_{j=1}^{H} M^{(j,λ)}_t for t ≤ H; S is a non-negative supermartingale with S_0 = H.
Ville's inequality: P(sup_{t≤H} S_t ≥ H/α₁) ≤ α₁. For the assumption channel, smoothed conformal
p-values of an exchangeable sequence are i.i.d. U(0,1) (Vovk et al. 2003); each Simple Jumper bet
1 + ε_k(p − ½), ε_k ∈ {−1, 0, 1}, has mean 1 and the jump step only redistributes capital, so the
total capital is a test martingale; Ville again. Union bound. ∎

*Remarks.* The claim channel needs only p_P(r̂) ≤ ε, not P = P_pre: **harmless drift does not trigger
it** (C-MAPSS FD001→FD003 in DECISIONS D7). The assumption channel trades that robustness for speed.
Naive monitors (repeated window tests, CUSUM tuned for detection) have no such guarantee and revoke
falsely 55–73% of the time at p = ε over 300 outcomes (D7).

## Theorem 3: bounded detection delay and silent exposure (Part I, teardown setting; not in the paper)

Suppose from covered asset ν on, V_i are i.i.d. Bernoulli(p) with p > ε (**harmful change**). Let
g(λ) = p log(1 + λ(1 − ε)) + (1 − p) log(1 − λε) and λ* = argmax_{λ ∈ Λ} g(λ) (g(λ*) > 0 for a fine
enough grid Λ, and g(λ*) → KL(p ‖ ε) as the grid refines). Let N be the number of post-change released
outcomes until the claim channel revokes. Then, **whatever happened before ν**,

    E[N] ≤ ( log(G H / α₁) + log(1/ε) ) / g(λ*).

*Proof.* R_λ,t ≥ M^{(ν,λ*)}_t because every summand is non-negative, so R̄_t ≥ M^{(ν,λ*)}_t / G. The
log of M^{(ν,λ*)} is a random walk with i.i.d. increments of mean g(λ*) > 0 and overshoot at most
log(1 + λ*(1 − ε)) ≤ log(1/ε). Wald's identity at the first passage of log(GH/α₁) gives the bound. ∎

**Corollary (silent exposure).** Let Δ be the inter-arrival time and L the longest episode. Assets
that enter under the stale certificate after ν number at most N + L/Δ + 1 (released outcomes lag
entry by at most one life, in-order release included). With the fleet directive (`directive=True`),
those already in service switch to the safe default at revocation, so their exposure is cut to the
steps taken before it.

The delay bound is independent of the change time ν. This is the property plain e-processes lack:
a long good run drives their capital towards 0 and the delay grows with ν (measured: 97 outcomes for
ν = 100; the detector: 46 at ν = 100, 44 at ν = 600, matching log(GH/α₁)/g(λ*) ≈ 12.2/0.15 ≈ 80 as an
upper bound).

## Putting it together

With probability at least 1 − δ − α₁ − α₂, simultaneously: the issued certificate's claim is true
on P_pre (Thm 1); while the claim and the assumption hold, it is not revoked within H assets (Thm 2);
and if a harmful change occurs, the expected number of assets exposed to the stale certificate is
bounded by a quantity logarithmic in H/α₁ and independent of when the change occurs (Thm 3).
Revocation is an operational state (safe default + re-certification on post-revocation assets),
so the lifecycle repeats the guarantee for each new certificate.

## Assumptions to state in the paper

1. Assets are i.i.d. within a regime (entry order). Fleet-level coupling, e.g. shared maintenance
   crews, is out of scope.
2. Teardown labels: an episode's outcome is revealed when it ends (DECISIONS D9).
3. The rule is fixed while a certificate is active (no online tuning); the predictor is frozen.
4. Calibration and proposal data are disjoint.

---

# Part II: teardown-free certificates (the preventive censoring paradox)

## Setting (changes w.r.t. Part I)
Asset i has hidden end of life T_i. The rule triggers at a stopping time τ_i of the observed
history. Without teardown, after a planned replacement at C_i we only learn T_i > C_i. The
margin violation is V_i = 1{T_i − τ_i < k} (failure before the trigger included). Write
F_i = 1{T_i ≤ τ_i} (visible failure) and H_i = 1{τ_i < T_i < τ_i + k} (hidden late replacement).

## Theorem 4 (impossibility without exploration)
If every trigger is followed by immediate replacement (no delay, no teardown), then for any
pre-shift law P_0 there is a law P_1 with the same law of everything observed,
(X_{1:min(T,τ)}, min(T, τ), F), and E_{P_1}[V] = P_0(F = 1) + P_0(F = 0) = 1.
*Proof.* Keep P_0 up to τ; given T > τ, move all mass of T to τ + 1. Observed data are identical
(every unit with T > τ is censored at τ), but every such unit now violates the margin. ∎
Consequence: no monitor based on observed data (outcome, signature or risk channel) can detect a
shift that only erodes margins, with power above its false-alarm level. Evidence must be bought.

## Near-miss and the shield
During an audit delay a shield replaces the asset at the first step s ∈ (τ, τ + k − 1] where a
predictable risk feature (the predictor's lower quantile) is ≤ k_crit. Define the near-miss
N_i = 1{shield fires in the window before T_i} and the controlled quantity V⁺_i = V_i ∨ N_i ≥ V_i.
The shield removes positivity exactly for units about to fail, so V itself is not identifiable
under shielded audits; V⁺ is, and certificates/monitors are stated for V⁺. (Without a shield,
V⁺ = V.)

## Theorem 5(i) (unbiased IPCW loss)
Let A_i ~ Bernoulli(p_i) be drawn at τ_i independently of the future given the history, with
p_i ≥ p_min a function of the history up to τ_i. An audited asset is kept for k − 1 more steps
(or until the shield fires). Define L_i = F_i + (1 − F_i) A_i V⁺_i / p_i. Then
E[L_i | history up to τ_i] = E[V⁺_i | history up to τ_i] and L_i ∈ [0, 1/p_min].
*Proof.* On F_i = 0 the audit reveals V⁺_i exactly (failure in the window, shield abort, or survival
to τ + k − 1, which implies T − τ ≥ k); A_i is independent of V⁺_i given the history. ∎

## Theorem 5 (anytime-valid teardown-free revocation)
Release the losses L in entry order. H0 is E[V⁺_i | past] ≤ ε for all i. Two detectors are valid
under H0.

(a) **Betting detector (used in all results).** Any test martingale ∏(1 + λ_i(L_i − ε)) with
predictable λ_i ∈ [0, λ_max] has P(ever revoke) ≤ α at threshold 1/α. Averages of such martingales, including
mixtures over bets and start times, are covered too. So is the detector of Theorem 8, with plain
or centered IPCW losses.
- *Why.* Theorem 5(i) gives E[1 + λ_i(L_i − ε) | past] ≤ 1. Every factor is ≥ 1 − c̄ > 0, because
  λ_max(ε − L_min) = c̄ < 1, where L_min = 0 for plain IPCW and ε − ε/p_min for centered IPCW.
- *What this covers.* Ville's inequality then gives the bound with no horizon. Any predictable
  p_i is allowed: stratified designs, and escalation after an alarm (verify-on-alarm,
  Proposition 9).

(b) **Shiryaev–Roberts grid of Part I.** With bets 1 + λ(L − ε) for λ ∈ (0, 1/ε) and L ≥ 0, it has
P(false revocation within H outcomes) ≤ α at threshold H/α. It is kept as a baseline: it pays
log H extra nats (Theorem 8(e), price-of-evidence figure).

In both cases the detection delay in assets grows like 1/p, while the failures paid stay at
Theorem 7's floor.

## Theorem 6 (teardown-free recertification)
After a revocation, n assets under the safe default are explored (kept until the shield fires, or
to failure). For a candidate rule π' and an explored asset j with observed end C_j:
U_j(π') = 0 if π' triggers at τ'_j with τ'_j + k − 1 ≤ C_j and no failure was observed before
(survival to C_j proves T_j − τ'_j ≥ k); U_j(π') = V_j(π') exactly if a failure revealed T_j; else
U_j(π') = 1. Then U_j(π') ≥ V⁺_j(π') a.s., so Clopper–Pearson on Σ U_j with fixed-sequence
Learn-then-Test gives P(E[V(π̂)] > ε) ≤ δ for the certified rule π̂ (exchangeable post-shift assets).
Proposition (monotone observability): candidates that trigger at least k − 1 steps before the
explored end are fully observed, so conservative fallbacks are always certifiable; aggressive rules
can only be certified by exploring longer, i.e. paying more exploration risk.

## Theorem 7 (the price of evidence: a minimax lower bound on audit failures)
**Setting.** Assets after the change are i.i.d. For each asset the operator picks A_i ∈ {0, 1}
(audit or not), as a function of past observations and auxiliary randomness only. This is a
non-informative allocation; the informative case is Remark 4.
- An audited asset reveals V⁺_i.
- If V_i = 1, the asset fails in service unless the shield catches it. The shield catches it
  with probability r, its recall on true violators.
- Let 𝒯 be a revocation time: any stopping time of the observation filtration.

**Theorem.** Fix ε < μ₁ < 1. There exist two laws:
- a boundary null P₀ with E[V⁺] = ε;
- an alternative P₁ with E[V⁺] = μ₁, sharing P₀'s pre-trigger signatures and its law of every
  unaudited observation.

For every 𝒯 with P₀(𝒯 < ∞) ≤ α and P₁(𝒯 < ∞) = 1, and every predictable allocation:

  E₁[F] ≥ (1 − r) · μ₁ · log(1/α) / KL(μ₁ ‖ ε),

where F is the number of audit-induced failures before 𝒯. The bound does not depend on the
propensities: constant, stratified, escalating or adaptive.

*Construction.* Take any pre-shift law and apply the mass-moving map of Theorem 4 in both
directions.
- Under P_j (j = 0, 1), each asset draws V⁺ ~ Bern(m_j), with m₀ = ε and m₁ = μ₁, independently
  of its signature and its trigger time τ.
- Given V⁺ = 1 and an audit, the asset fails at τ + 1 with probability 1 − r. Otherwise the shield
  fires at τ + 1.
- Given V⁺ = 0, the asset survives the audit window along a path whose law does not depend on j.
- Unaudited assets are replaced at τ. Their observation is (X_{1:τ}, τ), with the same law under
  P₀ and P₁.

So the likelihood ratio of the whole observation process is a product over audited assets only:

  Λ_t = Σ_{i ≤ t} A_i ℓ(V⁺_i), with ℓ(1) = log(μ₁/ε) and ℓ(0) = log((1 − μ₁)/(1 − ε)).

*Proof.* Assume E₁[N] < ∞, where N is the number of audits before 𝒯; otherwise E₁[F] = ∞ and
there is nothing to show. P₁(𝒯 < ∞) = 1, so a change of measure on F_𝒯 and Jensen give

  α ≥ P₀(𝒯 < ∞) = E₁[e^{−Λ_𝒯}] ≥ e^{−E₁[Λ_𝒯]},  so  E₁[Λ_𝒯] ≥ log(1/α).

A_i is predictable and V⁺_i is independent of the past under P₁. Wald's identity therefore gives
E₁[Λ_𝒯] = E₁[N] · KL(μ₁ ‖ ε) and E₁[F] = (1 − r) μ₁ E₁[N]. ∎

**Remarks.**
1. *p sets the delay, not the price.* The expected detection delay in assets is
   ≥ E₁[N]/p_max. Raising audit rates buys time, never safety.
2. *The price falls only through the shield's miss rate (1 − r).* But a shield that is still sharp
   after a shift is itself a valid post-shift RUL predictor (D21). For shifts that make the
   predictor stale, r is small.
3. *The price is large near the boundary.* For ε = 0.1 and α = 0.05 it is 8.1 failures at
   μ₁ = 0.25 and 3.9 at μ₁ = 0.4. This is why label-free channels (assumption, risk) are needed
   companions of the claim channel. They can revoke at zero failure cost, but they certify
   nothing about V.
4. *Informative allocation.* If A_i depends on a covariate X_i at the trigger, and the audited
   violation rate in stratum x is μ₁(x), the same proof gives

     E₁[F] ≥ (1 − r) log(1/α) · inf_x μ₁(x) / KL(μ₁(x) ‖ ε).

   The ratio μ/KL(μ ‖ ε) is decreasing in μ. Targeting clearly-violating strata therefore lowers
   the price, while targeting borderline strata (μ₁(x) near ε) raises it. That is what the
   ipcw-c-strat design pays in Track P (D23, S4).
5. *Unknown change time.* If the change happens at an unknown time after the detector starts,
   apply the theorem conditionally on the pre-change history. The false-alarm budget then left
   is still ≤ α, so the bound holds for the post-change failures.

## Theorem 8 (a detector that attains the price)
**Loss.** Centered IPCW loss L_i = ε + A_i(V⁺_i − ε)/p_i. A visible in-service failure gives
L_i = 1. Let x_i = L_i − ε. Bets are capped so that 1 + λ x_i ≥ 1 − c̄ > 0, with c̄ = 0.5 and
λ_max = c̄ · p_min/ε.

**Detector (final design, D28).** M_t = ½ E_t + ½ G_t. Revoke when M_t ≥ 1/α.
- *EWMA-GRAPA wealth.* E_t = ∏_{i ≤ t}(1 + λ_i x_i). λ_i maximises the exponentially weighted
  (half-life 20) empirical log-wealth Σ_{j<i} w_j log(1 + λ x_j) over [0, λ_max]. This is the exact
  growth-rate-optimal plug-in of Waudby-Smith & Ramdas, with forgetting.
- *Geometric λ-mixture e-detector.* G_t = (1/K) Σ_k S^k_t over a grid of K = 20 bets
  λ_k = (p_min/ε) · g_k, with g_k geometric from 0.02 to 0.5. Each bet uses mixed start times:

    S^k_t = Σ_{j ≤ t} w_j ∏_{j ≤ i ≤ t}(1 + λ_k x_i) + Σ_{j > t} w_j,

  with w_j = c/((j+1) log²(j+1)) and Σ w_j = 1.
- The halves are fixed at ½ and not tuned; weights from ¼ to ½ were indistinguishable in pilots
  (D28).

(a) **Validity.** Under any null with E[V⁺_i | past] ≤ ε, E[x_i | past] ≤ 0 for every
predictable p_i, stratified included, and every factor 1 + λ x_i is positive. So:
- E is a non-negative supermartingale (λ_i is predictable);
- each fixed-start, fixed-λ product is a non-negative supermartingale;
- S^k, G and M are averages of these, with total initial mass 1.

M is therefore a test supermartingale. By Ville's inequality, P(sup_t M_t ≥ 1/α) ≤ α: an anytime
guarantee with no horizon.

(b) **Kelly identity.** For constant p, an audited asset gives x ∈ {(1 − ε)/p, −ε/p} and an
unaudited one gives x = 0 (factor 1). The optimal bet is therefore λ*/p = b*, with
b* = (μ₁ − ε)/(ε(1 − ε)). The factor on an audited asset is then

  1 + b*(V⁺ − ε) = (μ₁/ε)^{V⁺} ((1 − μ₁)/(1 − ε))^{1 − V⁺},

exactly the likelihood ratio of Theorem 7. Hence the optimal growth rate is p · KL(μ₁ ‖ ε) per
asset, or KL per audit. This needs b* ≤ c̄/ε, i.e. μ₁ ≤ ε + c̄(1 − ε): 0.55 for c̄ = 0.5.

(c) **Attainment.** Assume constant p, i.i.d. post-change assets, and b*ε ∈ [0.02, 0.5], i.e.
μ₁ ∈ [0.118, 0.55] for ε = 0.1.
- Lower-bound M_t by a single term: ½ · (1/K) · w_1 times the wealth of grid bet k*, the grid
  point closest to λ*.
- The grid is geometric with ratio 25^(1/19) = 1.1846, so the growth rate of λ_{k*} is ≥ (1 − η) · KL per
  audit. Here η = max over μ₁ of the relative growth loss, computed exactly: η ≤ 0.0065 on the
  whole range (0.00645 at μ₁ = 0.1197; η ≤ 0.0063 for μ₁ ≥ 0.125; paper/checks/check_delta.py).
- log M_n ≥ Σ_{audits} log(1 + λ_{k*} x_i) − log(2K/w_1). This is a random walk with drift
  ≥ (1 − η) KL per audit, shifted by a constant.
- Wald's identity, with bounded overshoot (|log(1 + λ x)| is bounded), gives

    E₁[N] ≤ (log(1/α) + log(2K/w_1) + O(1)) / ((1 − η) KL(μ₁ ‖ ε)),

  and E₁[F] = (1 − r) μ₁ E₁[N].

So E₁[F] / (Theorem 7 bound) → 1/(1 − η) ≤ 1.0065 as α → 0. The constant log(2K/w_1) is the whole
price of not knowing μ₁. Unlike the running-GRAPA argument used for D25, this proof needs no
regret bound.

(d) **Plain IPCW is not efficient.** Plain IPCW bets 1 + λ(A V⁺/p − ε). It loses a factor (1 − λε)
on every unaudited asset, so its best growth rate is strictly below p · KL: by 9–17% for
p ∈ [0.1, 0.3], μ₁ ∈ [0.2, 0.4] and ε = 0.1 (computed numerically).

(e) **Why two halves (no single detector wins every regime).**
- After a change at asset ν, the start term w_ν of G costs log(1/w_ν) ≈ log ν + 2 log log ν
  extra nats.
- The EWMA half forgets the pre-change past within a few half-lives. It therefore pays roughly
  a constant after a moderate ν, at the cost of a noisier bet: the gap does not vanish as α → 0.
- The average pays at most log 2 against whichever half is better, so it inherits the better
  regime of each.
- A detector with the Shiryaev–Roberts guarantee (no false alarm within H assets) can use
  uniform start weights w_j = 1/H and pay log H for any ν ≤ H (`horizon=H`). Anytime validity
  forbids this, because the weights must sum to at most 1. This is why horizon-H baselines win
  at very late changes (results/STRONG_STATS.md, D29).

**Implementation.**
- Monitor: `BettingClaimDetector(eps, alpha, loss_min=design.min_loss())`. The default is
  method="hybrid"; add `horizon=H` for the horizon variant.
- Audit design: `AuditDesign(center=eps)`.
- Ablations: method="grapa" (D25), method="agrapa".

**Simulation.** Setup: ε = 0.1, p = 0.3, 1,000 paired replicates (results/sim2,
results/F3_REPEAT.md). The ratio of mean failures to the bound shrinks toward 1 as α → 0:

| | α = 0.05 | α = 10⁻⁶ |
|---|---|---|
| Final detector, μ₁ = 0.25 | 1.44 | 1.17 |
| Final detector, μ₁ = 0.4 | 1.60 | 1.17 |
| D25, μ₁ = 0.25 | 1.68 | 1.23 |
| D25, μ₁ = 0.4 | 1.75 | 1.20 |
| aGRAPA (ablation), μ₁ = 0.25 / 0.4 | 1.89 / 2.35 | 1.59 / 1.87 (no convergence) |
| Oracle SPRT that knows μ₁, μ₁ = 0.25 / 0.4 | 1.12 / 1.26 | 1.01 / 1.04 |

At α = 0.05 even the oracle pays 12–26% above the bound, because of overshoot and discreteness.
The decrease is significant for both μ₁ values (F3 repeat, Holm p = 2e-4).

**Against 6 stronger baselines.** 17 change scenarios, 1,000 common-random-number replicates
each (results/STRONG_STATS.md). The final detector has the smallest worst-case competitive
ratio, R = 1.65 [1.63, 1.68], vs 2.22–24.3 for the baselines. All 6 comparisons are significant
(Holm p = 6e-4).

## Proposition 9 (revoke-on-alarm vs verify-on-alarm)
Label-free channels (assumption, risk) observe no V, so by Theorem 4 they cannot certify anything
about the claim; they can only *direct where evidence is bought*. Two valid policies follow.
(a) Revoke-on-alarm: alpha is split by a union bound and any channel revokes; P(false revocation)
<= alpha; revocation costs zero failures but also fires on harmless drift (needless revocations,
paid in exploration).
(b) Verify-on-alarm: an alarm raises the audit propensity of later triggers to p_alarm. The
alarm time is a stopping time of the observed history, so propensities stay predictable, Theorem 5(i)
and Theorem 8 hold unchanged, and only the claim channel revokes at full alpha:
P(false revocation) <= alpha, and a harmless drift is never revoked unless the claim test
rejects. The price is Theorem 7's failure floor, paid only after an alarm, at delay ~ 1/p_alarm.
Neither policy dominates: (a) wins when shifts are harmful and failures are expensive, (b) when
drift is frequent and mostly harmless. The benchmark reports both.

## What is new relative to prior work (to verify in the full literature audit)
Selective labels and IPCW are classical; anytime-valid tests with delayed outcomes exist
(Lindon & Kallus 2026); conformal survival bounds exist (Davidov et al. 2025). New here: the
censoring is created by the certified rule itself, the controlled quantity is a temporal-logic margin
with a finite window (so audits are bounded delays, not run-to-failure), the shield/near-miss
construction that restores identifiability, and the closed loop of teardown-free revocation and
recertification on a fleet.
