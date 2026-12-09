# Related work: verified citations (checked 2026-11-12)

Every entry below was checked against its arXiv / proceedings listing. Do not cite anything that
is not on this list without checking it first. Never cite "Bai, Fang & Chen, MDPI Axioms 2026"
(unverifiable).

| Ref | What it does | How we differ |
|---|---|---|
| Giacobbe, Henzinger, Kueffner, Yu, Žikelić. *Runtime Monitoring of Supermartingale Certificates*. arXiv 2610.19701 (Oct 2026) | Monitors one trajectory of a stochastic system and alarms once there is statistical evidence that a supermartingale certificate is violated (sim-to-real gap). **Closest competitor.** | They observe the trajectory; for us, the certified action (preventive replacement) *hides* the outcome it is certifying (the preventive censoring paradox). We price this (Thm 7: failures before detection ≥ μ₁·d/KL, independent of the audit rate), match it with centered IPCW betting (Thm 8), and recertify without teardown. |
| Prinster, Han, Liu, Saria. *WATCH: Adaptive Monitoring for AI Deployments via Weighted-Conformal Martingales*. ICML 2025, arXiv 2505.04608 | Weighted-conformal test martingales; tolerate benign input shift, alarm on harmful shift. | Our label-free assumption channel is in this family. Our claim channel works under self-censored labels, and the alarm can trigger verification instead of revocation (Prop 9). |
| Prinster, Fannjiang, Park, Cho, Liu, Saria, Stanton. *Conformal Policy Control*. ICML 2026, arXiv 2603.02196 | Conformal calibration of how far a new policy may deviate from a safe reference policy. | Offline/batch risk control. We certify maintenance rules as STL specs with anytime revocation and recertification on a censored stream. |
| Khosravi, Huo. *Conformal Selective Acting: Anytime-Valid Risk Control for RLVR-Trained LLMs*. NeurIPS 2026, arXiv 2605.20270 | Ville-type e-processes on a Bonferroni grid of thresholds give an anytime selective-risk bound. | Losses are observed whenever the model acts. Here acting hides the loss, so the observation design (audits, shields) is part of the method. |
| Lindon, Kallus. *Design-Based Anytime-Valid Inference for Randomized Experiments with Delayed Outcomes and Staggered Entry*. arXiv 2603.25971 (v1 title: *Anytime-Valid Inference Under Outcome Delay*) | Randomization-based confidence sequences under outcome delay. | Closest statistical relative of audits-as-randomized-delays. We add the safety cost of each audit (a failure) and the lower bound on it. |
| Davidov, Feldman, Shamai, Kimmel, Romano. *Conformalized Survival Analysis for General Right-Censored Data*. ICLR 2025 | Conformal lower prediction bounds under general right-censoring. | Censoring there is exogenous; ours is caused by the certified policy itself (endogenous). |
| Podkopaev, Ramdas. *Tracking the Risk of a Deployed Model and Detecting Harmful Distribution Shifts*. ICLR 2022 | Sequential risk tracking with confidence sequences. | Assumes labels arrive. Our risk channel is the label-free analogue. |
| Waudby-Smith, Ramdas. *Estimating means of bounded random variables by betting*. JRSS-B 2024 | Betting confidence sequences, aGRAPA. | We use the predictable aGRAPA plug-in on centered IPCW losses (lower-bounded by ε − ε/p). |

| Helmbold, Littlestone, Long. *Apple Tasting*. Information and Computation 2000; Raman et al., *Apple Tasting: Combinatorial Dimensions and Minimax Rates*, arXiv 2310.19064 | Partial feedback: the label is seen only when the learner acts; √T-type mistake lower bounds. | **Mirror image**: here the label is seen only when we *withhold* the action, and each look can cost a failure. Our bound counts failures to detection (a testing quantity), not regret. Must be cited and contrasted in the intro. |
| ter Schure, Pérez-Ortiz, Ly, Grünwald. *The Anytime-Valid Logrank Test* (arXiv 2011.06931) | Anytime-valid survival testing under (independent) right-censoring. | Their censoring is non-informative; ours is caused by the policy under test and is informative by design. |

Novelty sweep (2026-11-12, 4 extended searches: PdM + censoring + e-process; self-censoring + audit;
anytime-valid censoring; apple tasting + safety): no prior work combines (i) a certified policy whose
action hides its own outcome, (ii) anytime-valid certification and revocation, and (iii) a lower bound
on the failures any detector must pay. Repeat this sweep just before submission.

Still to do before writing: a broader sweep for "preventive maintenance + conformal / e-process",
"self-censoring / performative censoring", and "audit sampling under safety cost".
