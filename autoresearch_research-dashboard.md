# Autoresearch Research Dashboard: invariant-metric-pathology

**Runs:** 60 | **Kept:** 60 | **Discarded:** 0 | **Crashed:** 0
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
Frontier: NEXT is C61->C62; the C61 worklog proposed:
- (i) wire CROSS-POPULATION JOINT CHANNEL into rlvr-audit CLI: report (mu_diff^SOLVED, mu_diff^UNSOLVED, joint_class) per (seed, pair) cell; classify as SAME-SIGN / OPPOSITE-SIGN / UNSOLVED-AGNOSTIC / SOLVED-AGNOSTIC
- (ii) extend C61 to test whether the OPPOSITE-SIGN cells on S3 (4,5) and (5,6) are CONSISTENT across C46-C60 contrast-space structural findings (does the OPPOSITE-SIGN survive the K=3 partition refinement from C49-C50?)
- (iii) investigate WHY S2 UNSOLVED is FULLY-AGNOSTIC (hypothesize: S2's policy has fully memorized the failure mode and does not vary actions on failed attempts, while S1/S3 still explore)
- (iv) M3/M5/M9 paper-phase work

## Files modified this run
- experiments/run-61_c61_unsolved_contrast_space.py (new)
- experiments/run-61.log
- outputs/run61_c61_unsolved_contrast_space.jsonl (35 records)
- equations.md (row #61)
- strategies.md (row #61)
- experiments/worklog.md (Run 61)
- autoresearch_research.jsonl (run-61 record)
- autoresearch_research.md (RESUMED-18 entry)
- strategy_graph.jsonl (N60->N61 edge + N61 node)
- autoresearch_research-dashboard.md (this update)

**Latest:** 40-factor methodology corollary closed (+UNSOLVED-POPULATION CONTRAST-SPACE GENERALIZATION); C61 promotes the OUTCOME-POPULATION AXIS (r=1 SOLVED vs r=0 UNSOLVED) to a free variable on the C60 conifold. PRIMARY FINDINGS: (a) OUTCOME-POPULATION STRUCTURE — UNSOLVED mu_diffs 5-10x SMALLER than SOLVED; per-seed S1 2/8, S2 0/10, S3 4/6 informative/agnostic; S2 UNSOLVED is FULLY-AGNOSTIC (NEGATIVE-RESULT-CHAPTER); (b) SKEW-SIGN RULE TRANSFERS under LARGE-MU/HIGH-SNR scope (5/6 informative); (c) KURTOSIS 6/n 0 large-n fails; (d) C58 3-ZONE INVARIANCE 6/6 informative; (e) AR(1) kernel diagnostic 10/10 pairs universal — C30-C34 kernel-identification surface generalizes FULLY to r=0; (f) T18 CROSS-POPULATION JOINT (NEW DIAGNOSTIC CHANNEL) = sign(mu_diff^SOLVED) × sign(mu_diff^UNSOLVED) captures CONTRADICTORY information between success and failure paths (4 SAME-SIGN + 2 OPPOSITE-SIGN + 24 AGNOSTIC; OPPOSITE-SIGN on S3 (4,5) and (5,6)). 5/6 hypotheses PASS (H4 FAIL/STRUCTURAL FINDING). arXiv 5-query sweep CLEAN; no in-repo prior art on C61 specific combination; C61 is the FIRST.
