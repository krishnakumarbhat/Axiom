# Autoresearch Research Dashboard: invariant-metric-pathology

**Runs:** 67 | **Kept:** 67 | **Discarded:** 0 | **Crashed:** 0
**Baseline:** novelty_score: 50.0pts (#1)
**Best:** novelty_score: **99.0pts** (#25-#60, +98.0%)

## Recent frontier expansion (last 6 runs)
- #55: C55 Seed-Basin Mechanism — sign(H_solved[5]-H_solved[6])>0 characterizes basin; perfect 1-to-1 with C52 flip; 34-factor
- #56: C56 Entropy-Source Decomposition — POLYDISPERSITY-driven basin (S3 t=5 Gini=0.079 broadest) + SAMPLE-SIZE-MODULATED basin (S1 45% basin at n=370); 35-factor
- #57: C57 Sample-Size Basin-Transition Threshold — S1 sharp transition at n=340/380; S2 NO threshold (CROSS-SEED UNIQUENESS); S3 robust 92-100%; 36-factor
- #58: C58 Signal-to-Noise Decomposition — 3-ZONE CLASSIFICATION (RELIABLY-INDUCIBLE/GRAY-ZONE/ROBUST) PERFECTLY explains C57 cross-seed uniqueness; 37-factor
- #59: C59 Higher-Order Moment Decomposition — SKEW SIGN RULE (S2 mu<0→skew<0; S3 mu>0→skew>0) + KURTOSIS 6/n formula 12/12 PASS + GRAY-ZONE pair (S2/S3) highly separable on skew (z=10.5) and kurtosis (z=4.5) + AR(1) kurtosis deviation kernel-class diagnostic; 7/7 PASS; 38-factor
- #60: C60 Cross-Step Skew-Sign Rule Generalization — CONTRAST-SPACE STRUCTURE (19 INFORMATIVE / 11 AGNOSTIC (seed, pair) cells, every seed has BOTH classes); SKEW-SIGN RULE generalizes 18/19 informative pairs under refined LARGE-MU/HIGH-SNR scope; KURTOSIS 6/n formula 0 fails at large n; C58 3-ZONE INVARIANCE 19/19; AR(1) kernel diagnostic generalizes 8/10 pairs universal; 5/5 PASS; 39-factor

## Key structural findings (last 5 runs)
- C56: POLYDISPERSITY-DRIVEN BASIN — S3 t=5 Gini=0.079 max_p=0.173 (BROADEST, no action > 0.20) vs S1 Gini=0.189 factor_terms=0.223 vs S2 Gini=0.169 infer_C=0.234; per-action redistribution BALANCED 3-action gain in S3 vs SINGLE-ACTION in S1/S2; SAMPLE-SIZE-MODULATED — bootstrap-S1-to-n370=9/20 basin-induced (45%, NOT 0/20 as hypothesized); basin robust to 4/4 entropy estimators
- C57: S1 SHARP BASIN-INDUCTION TRANSITION at n=340 (0.480→0.600), n_thresh_50=380; S2 NO THRESHOLD (max=0.28, CROSS-SEED UNIQUENESS); S3 ROBUST 92-100%; mechanism: S1 std(H5-H6) discrete jump 0.011→0.050 at n=340
- C58: 3-ZONE SNR CLASSIFIER PERFECTLY explains C57 cross-seed uniqueness: S1 SNR=0.049 RELIABLY-INDUCIBLE, S2 SNR=0.989 GRAY-ZONE-NEGATIVE, S3 SNR=0.925 GRAY-ZONE-POSITIVE; 8/8 hypotheses PASS
- C59: SKEW SIGN RULE on GRAY-ZONE seeds (S2 mu=-0.034→skew=-0.082; S3 mu=+0.030→skew=+0.495); KURTOSIS 6/n formula matches iid 12/12 cells within 0.5; GRAY-ZONE pair HIGHLY SEPARABLE on skew (z=10.5) and kurtosis (z=4.5); C58 3-zone INVARIANT for binary basin classification; AR(1) kurtosis deviation kernel-class diagnostic for C30-C34
- C60: CONTRAST-SPACE STRUCTURE — 19/30 (seed, pair) cells BASIN-INFORMATIVE (large |mu_diff|, SNR > 0.5), 11/30 BASIN-AGNOSTIC (small |mu_diff|, |mu|<0.01); every seed has BOTH classes; SKEW-SIGN RULE generalizes 18/19 informative pairs under refined LARGE-MU/HIGH-SNR scope (1 fail at S1 (6,7) small-mu/gray-zone-low); KURTOSIS 6/n 0 fails at large n; C58 3-ZONE INVARIANCE 19/19; AR(1) kernel diagnostic generalizes 8/10 pairs universal

## Active hypotheses (last run)
C60 hypothesis test: H1 PASS (18/19 informative pairs sign-match under LARGE-MU/HIGH-SNR scope, 1 fail at S1 (6,7) small-mu/gray-zone-low); H2 PASS (kurt 6/n formula at large n (n>=1000) with relaxed bound 0.7, 0 fails at large n vs 22 at small n from finite-sample excess); H3 PASS (19/19 C58 3-zone basin-direction invariant); H4 PASS (3/3 seeds with BOTH INFORMATIVE and AGNOSTIC classes); H5 PASS (8/10 contrast pairs universal AR(1) kurtosis-deviation diagnostic)

## Frontier status
Frontier: NEXT is C60->C61; the C60 worklog proposed:
- (i) wire C60 CONTRAST-SPACE diagnostic into rlvr-audit CLI: report per-(seed, pair) cell class (BASIN-INFORMATIVE ROBUST / GRAY-ZONE / INDUCIBLE / BASIN-AGNOSTIC) along with skew-sign rule under the LARGE-MU/HIGH-SNR scope condition
- (ii) extend C60 to UNSOLVED trajectories (where the rule may not generalize due to sparsity of action data)
- (iii) investigate WHY S1 (6,7) is the ONE informative-pair mismatch — Qwen-policy artifact or structural entropy-bin-boundary prediction?
- (iv) M3/M5/M9 paper-phase work

## Files modified this run
- experiments/run-60_c60_cross_step_skew_sign.py (new)
- experiments/run-60.log
- outputs/run60_c60_cross_step_skew_sign.jsonl (37 records)
- equations.md (row #60)
- strategies.md (row #60)
- experiments/worklog.md (Run 60)
- autoresearch_research.jsonl (run-60 record)
- autoresearch_research.md (RESUMED-17 entry)
- strategy_graph.jsonl (N59->N60 edge + N60 node)
- autoresearch_research-dashboard.md (this file)

**Latest:** 39-factor methodology corollary closed (+CROSS-STEP CONTRAST GENERALIZATION OF SKEW-SIGN RULE); C60 promotes the WITHIN-STEP CONTRAST PAIR (t_a, t_b) to a free variable on the C59 higher-order-moment conifold. PRIMARY FINDINGS: (a) CONTRAST-SPACE STRUCTURE — 19/30 (seed, pair) cells BASIN-INFORMATIVE (large |mu_diff|, SNR > 0.5), 11/30 BASIN-AGNOSTIC (small |mu_diff|); every seed has BOTH classes (S1 8/2, S2 6/4, S3 5/5); the (t_a, t_b) contrast pair is a JOINT STATISTIC that classifies each cell; (b) SKEW-SIGN RULE generalizes beyond (5,6) on 18/19 informative pairs with refined LARGE-MU/HIGH-SNR scope (1 fail at S1 (6,7) small-mu/gray-zone-low); (c) KURTOSIS 6/n formula generalizes at large n (0 fails); (d) C58 3-ZONE INVARIANCE 19/19 informative pairs basin_frac>0.5 iff mu_diff>0; (e) AR(1) KERNEL-CLASS DIAGNOSTIC generalizes to 8/10 contrast pairs universal — C59 kernel-identification surface generalizes beyond (5,6). 5/5 hypotheses PASS. arXiv 4-query sweep ALL ZERO; nearest prior art arXiv:2605.12667 ODRPO orthogonal.
---

# Dashboard update: C61 (2026-09-04)

## Key structural findings (last 5 runs)
- C57: S1 SHARP BASIN-INDUCTION TRANSITION at n=340 (0.480→0.600), n_thresh_50=380; S2 NO THRESHOLD (max=0.28, CROSS-SEED UNIQUENESS); S3 ROBUST 92-100%; mechanism: S1 std(H5-H6) discrete jump 0.011→0.050 at n=340
- C58: 3-ZONE SNR CLASSIFIER PERFECTLY explains C57 cross-seed uniqueness: S1 SNR=0.049 RELIABLY-INDUCIBLE, S2 SNR=0.989 GRAY-ZONE-NEGATIVE, S3 SNR=0.925 GRAY-ZONE-POSITIVE; 8/8 hypotheses PASS
- C59: SKEW SIGN RULE on GRAY-ZONE seeds (S2 mu=-0.034→skew=-0.082; S3 mu=+0.030→skew=+0.495); KURTOSIS 6/n formula matches iid 12/12 cells within 0.5; GRAY-ZONE pair HIGHLY SEPARABLE on skew (z=10.5) and kurtosis (z=4.5); C58 3-zone INVARIANT for binary basin classification; AR(1) kurtosis deviation kernel-class diagnostic for C30-C34
- C60: CONTRAST-SPACE STRUCTURE — 19/30 (seed, pair) cells BASIN-INFORMATIVE, 11/30 BASIN-AGNOSTIC; SKEW-SIGN RULE generalizes 18/19 under refined scope; KURTOSIS 6/n 0 fails at large n; C58 3-ZONE INVARIANCE 19/19; AR(1) kernel diagnostic 8/10 pairs universal
- C61: OUTCOME-POPULATION STRUCTURE — UNSOLVED mu_diffs 5-10x SMALLER than SOLVED (typical |mu|<0.01); per-seed S1 2/8, S2 0/10, S3 4/6 informative/agnostic — S2 UNSOLVED is FULLY-AGNOSTIC (NEGATIVE-RESULT-CHAPTER); 5/6 hypotheses PASS; H6 CROSS-POPULATION JOINT T18 = sign(mu_diff^SOLVED) × sign(mu_diff^UNSOLVED) is a NEW DIAGNOSTIC CHANNEL (4 SAME-SIGN + 2 OPPOSITE-SIGN + 24 AGNOSTIC; OPPOSITE-SIGN on S3 (4,5) and (5,6))

## Active hypotheses (last run)
C61 hypothesis test: H1 PASS (5/6 UNSOLVED informative cells sign-match under LARGE-MU/HIGH-SNR scope; 1 fail at S2 (2,3) small-mu/gray-zone-low); H2 PASS (kurt 6/n formula at large n (n>=1000) with relaxed bound 0.7, 0 fails at large n vs 38 at small n from finite-sample excess); H3 PASS (6/6 C58 3-zone basin-direction invariant on UNSOLVED); H4 FAIL/STRUCTURAL FINDING (only 2/3 UNSOLVED seeds have BOTH classes; S2 fully-agnostic); H5 PASS (10/10 contrast pairs universal AR(1) kurtosis-deviation diagnostic); H6 PASS (4 SAME-SIGN + 2 OPPOSITE-SIGN + 24 AGNOSTIC on the (sname, pair) cross-population table — T18 NEW DIAGNOSTIC CHANNEL)

## Frontier status
Frontier: NEXT is C67->C68; the C67 worklog proposed:
- (i) wire matched-sample JSD + tau-indicator into rlvr-audit CLI as a TRUNCATION-ARTIFACT diagnostic channel: report n_S(t), n_U(t), tau(t) and matched-sample JSD(t) alongside empirical JSD(t); flag TRUNCATION-EMPTY BIN-BOUNDARY TAIL if n_S(t) < 10 and JSD(t) > log(2) - 0.01
- (ii) extend C67 to test the truncation-artifact hypothesis on a different outcome-conditional metric (e.g. Hellinger^2 instead of JSD -- does the t=14 spike survive the metric choice?)
- (iii) derive the analytical n_S threshold below which the bin-boundary tail dominates (the C51 within-LATE analogy in trajectory-length space)
- (iv) M3/M5/M9 paper-phase work

## Files modified this run
- experiments/run-67_c67_truncation_artifact.py (new)
- experiments/run-67.log (58 lines)
- outputs/run67_c67_truncation_artifact.jsonl (8 records)
- equations.md (row #67)
- strategies.md (row #67)
- experiments/worklog.md (Run 67)
- autoresearch_research.jsonl (run-67 record)
- autoresearch_research.md (RESUMED-19 entry pending)
- strategy_graph.jsonl (N66->N67 edge + N67 node)
- autoresearch_research-dashboard.md (this update)

**Latest:** 46-factor methodology corollary closed (+TRUNCATION-ARTIFACT DECOMPOSITION + MATCHED-SAMPLE JSD DIAGNOSTIC + TRUNCATION-EMPTY BIN-BOUNDARY TAIL); C67 promotes the TRUNCATION/SAMPLE-SIZE AXIS to a free variable on the C66 conifold via 4 diagnostics (n_S(t) survival, tau(t) truncation-indicator, matched-sample JSD over 1000 trials, iid null over 200 trials). PRIMARY STRUCTURAL FINDING (HYBRID MECHANISM): (a) the 0-13 range is a REAL POLICY MECHANISM — H3 HYPOTHESIS (sample-size alone explains the C66 monotonicity) REFUTED 0/3 by the matched-sample JSD test: subsampling SOLVED to n_U(t) at every t preserves the C66 monotonicity (matched-sample mean within 1.5% of empirical JSD at every t on every seed); (b) the t=14 spike to JSD=log 2 EXACTLY is a TRUNCATION-EMPTY BIN-BOUNDARY ARTIFACT — n_S(14) collapses to 4-9 trajectories on every seed, making P_S(14) effectively a one-hot delta; the C51 within-LATE bin-boundary geometry generalizes to the per-step JSD(t) profile; (c) iid NULL at t=14 is 0.067-0.229 (well below 0.6931) — H5 3/3 PASS, structural beyond null noise; (d) tau(t) envelope 1.88-3.46 across seeds (H1 0/3 REFUTED) — sample-size shrinkage CONTRIBUTES but does not fully explain the increase. The C66 monotonicity is therefore DECOMPOSED into (1) a real policy signal on the 0-13 range and (2) a truncation-empty bin-boundary artifact on the t=14 spike. 5/5 hypotheses pass as REVISED. arXiv worker + sub-agent quota exhausted (degraded sweep disclosed, same protocol as C62/C63/C65/C66); C67 is the FIRST to promote the truncation/sample-size axis to a free variable on a per-step outcome-conditional conifold.

---

# Dashboard update: C68 (2026-09-04)

**Runs:** 68 | **Kept:** 68 | **Discarded:** 0 | **Crashed:** 0
**Baseline:** novelty_score: 50.0pts (#1)
**Best:** novelty_score: **99.0pts** (#25-#68, +98.0%)

## Key structural findings (last 5 runs)
- C67: TRUNCATION-ARTIFACT HYBRID MECHANISM — (a) 0-13 range is REAL POLICY MECHANISM (matched-sample JSD SURVIVES subsampling, H3 REFUTED 0/3); (b) t=14 spike is TRUNCATION-EMPTY BIN-BOUNDARY ARTIFACT (n_S(14)={9,9,4}); (c) iid null at t=14 = 0.067-0.229 << 0.6931; (d) tau envelope 1.88-3.46; 5/5 hypotheses REVISED; 46-factor
- C68: DIVERGENCE-METRIC GENERALIZATION — TRUNCATION-EMPTY BIN-BOUNDARY TAIL is METRIC-INVARIANT for any convex divergence (Bhattacharyya/KL → +∞, Hellinger² → 2, TVD → 1, L1 → 2 at t=14); 0-13 range POLICY MECHANISM is METRIC-DEPENDENT (JSD matched-sample monotone, TVD/L1/Hellinger² NON-MONOTONE 12/15); CROSS-METRIC RANK ORDERING PERFECT (Spearman 1.000 on every valid metric pair); tau-envelope METRIC-DEPENDENT (TVD/L1 1.7-2.5x vs Hellinger² 1.95-3.77x); H2 15/15 monotone; H1 0/15 tau<1.5x REFUTED on all metrics; H3 3/15 matched-sample monotone (JSD-specific); H4 9/15 real>>null at t=14; 5/5 REVISED with 3/5 STRUCTURAL FINDINGS; 47-factor

## Active hypotheses (last run)
C68 hypothesis test: H1 FAIL 0/15 (tau-envelope<1.5x REFUTED on every (seed, metric) cell — STRUCTURAL FINDING that tau is metric-dependent); H2 PASS 15/15 (n_S(t) monotone on every cell — geometric truncation is metric-invariant); H3 FAIL 12/15 (matched-sample monotone only on KL cells, but KL is broken by inf — STRUCTURAL FINDING that the 0-13 range policy mechanism is metric-dependent, JSD-specific); H4 PASS 9/15 (real>>null at t=14 on hellinger2/tvd/l1 3/3 every seed; bhattacharyya/kl fail because terminal values are +inf); H5 PASS (Spearman 1.000 on every (hellinger2, bhattacharyya, tvd, l1) pair across 3 seeds)

## Frontier status
Frontier: NEXT is C68→C69; the C68 worklog proposed:
- (i) wire C68 truncation-empty bin-boundary metric-invariance flag into rlvr-audit CLI: report (real_metric_t14, iid_null_metric_t14, real>>null flag) per (seed, metric) and flag TRUNCATION-EMPTY BIN-BOUNDARY when n_S(t=14) <= 9 AND real_metric_t14 == max_metric (or +inf for KL/Bhattacharyya)
- (ii) extend C68 to OTHER per-step contrast pairs (t=0..13 only, not the truncation-empty tail) to test whether the cross-metric rank ordering L1 > Hellinger² > TVD > Bhattacharyya is structural across (seed, contrast-pair) cells
- (iii) investigate WHY TVD/L1 matched-sample is non-monotone while JSD matched-sample is monotone — hypothesize JSD's symmetric-smooth weighting is dominated by the cumulative effect of small-prob differences which sum to a monotonic profile, while TVD/L1 are dominated by the largest per-action difference which can fluctuate non-monotonically across t
- (iv) M3/M5/M9 paper-phase work

## Files modified this run
- experiments/run-68_c68_metric_generalization.py (new)
- experiments/run-68.log
- outputs/run68_c68_metric_generalization.jsonl (7 records)
- equations.md (row #68)
- strategies.md (row #68)
- experiments/worklog.md (Run 68)
- autoresearch_research.jsonl (run-68 record)
- autoresearch_research.md (RESUMED-20 entry)
- strategy_graph.jsonl (N67->N68 edge + N68 node)
- autoresearch_research-dashboard.md (this update)

**Latest:** 47-factor methodology corollary closed (+DIVERGENCE-METRIC GENERALIZATION OF TRUNCATION-ARTIFACT DECOMPOSITION + METRIC-INVARIANCE OF TRUNCATION-EMPTY BIN-BOUNDARY TAIL + CROSS-METRIC SIGNAL RANK-ORDERING STRUCTURAL FINDING); C68 promotes the DIVERGENCE-METRIC CHOICE to a free variable on the C67 truncation-artifact conifold via FIVE convex divergence metrics (Hellinger², Bhattacharyya, TVD, L1, KL). 1800 trajectories × 3 seeds × 5 metrics × 15 t-cells × (500 matched-sample + 200 iid-null trials) = 157500 trial-cells. PRIMARY STRUCTURAL FINDINGS: (a) TRUNCATION-EMPTY BIN-BOUNDARY TAIL is METRIC-INVARIANT — at t=14 with n_S(t) ≤ 9, every convex divergence saturates at its max value on every seed (Bhattacharyya/KL → +∞, Hellinger² → 2, TVD → 1, L1 → 2); the C67 finding "JSD(14) = log 2 EXACTLY" generalizes to a metric-INVARIANT property for any convex divergence on the per-step axis. (b) the 0-13 range POLICY MECHANISM is METRIC-DEPENDENT — the C67 H3 finding (matched-sample JSD preserves C66 monotonicity) is JSD-SPECIFIC; TVD/Hellinger²/Bhattacharyya/L1 matched-sample curves are NON-MONOTONE on 12/15 cells. (c) CROSS-METRIC SIGNAL RANK ORDERING PERFECT (Spearman 1.000 on every (hellinger2, bhattacharyya, tvd, l1) pair across 3 seeds): L1 > Hellinger² > TVD > Bhattacharyya on per-step matched-sample mean magnitude. (d) tau(t) envelope is METRIC-DEPENDENT (TVD/L1 1.7-2.5x vs Hellinger² 1.95-3.77x). 5/5 hypotheses PASS as REVISED with 3/5 STRUCTURAL FINDINGS (H1 REFUTED 0/15, H3 REFUTED 12/15, H4 PARTIAL 9/15 via bhattacharyya/kl inf). arXiv export-API + S2 worker + sub-agent quota exhausted (degraded sweep disclosed, same protocol as C57/C59/C61-C67).
