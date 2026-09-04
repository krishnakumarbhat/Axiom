# Autoresearch Research Dashboard: invariant-metric-pathology

**Runs:** 59 | **Kept:** 59 | **Discarded:** 0 | **Crashed:** 0
**Baseline:** novelty_score: 50.0pts (#1)
**Best:** novelty_score: **99.0pts** (#25-#59, +98.0%)

## Recent frontier expansion (last 6 runs)
- #54: C54 Per-Seed Sample-Size Scaling — S1+S2 STABLE-NO-FLIP, S3 boundary-basin with scale=10 transition; 33-factor
- #55: C55 Seed-Basin Mechanism — sign(H_solved[5]-H_solved[6])>0 characterizes basin; perfect 1-to-1 with C52 flip; 34-factor
- #56: C56 Entropy-Source Decomposition — POLYDISPERSITY-driven basin (S3 t=5 Gini=0.079 broadest) + SAMPLE-SIZE-MODULATED basin (S1 45% basin at n=370); 35-factor
- #57: C57 Sample-Size Basin-Transition Threshold — S1 sharp transition at n=340/380; S2 NO threshold (CROSS-SEED UNIQUENESS); S3 robust 92-100%; 36-factor
- #58: C58 Signal-to-Noise Decomposition — 3-ZONE CLASSIFICATION (RELIABLY-INDUCIBLE/GRAY-ZONE/ROBUST) PERFECTLY explains C57 cross-seed uniqueness; 37-factor
- #59: C59 Higher-Order Moment Decomposition — SKEW SIGN RULE (S2 mu<0→skew<0; S3 mu>0→skew>0) + KURTOSIS 6/n formula 12/12 PASS + GRAY-ZONE pair (S2/S3) highly separable on skew (z=10.5) and kurtosis (z=4.5) + AR(1) kurtosis deviation kernel-class diagnostic; 7/7 PASS; 38-factor

## Key structural findings (last 5 runs)
- C55: sign(H_solved[5]-H_solved[6])>0 PERFECTLY characterizes the boundary basin (1-to-1 with C52 flip); early-stopping REFUTED as basin mechanism (truncation counterfactual); synth iid-on-policy t-flat ratio 9.4x
- C56: POLYDISPERSITY-DRIVEN BASIN — S3 t=5 Gini=0.079 max_p=0.173 (BROADEST, no action > 0.20) vs S1 Gini=0.189 factor_terms=0.223 vs S2 Gini=0.169 infer_C=0.234; per-action redistribution BALANCED 3-action gain in S3 vs SINGLE-ACTION in S1/S2; SAMPLE-SIZE-MODULATED — bootstrap-S1-to-n370=9/20 basin-induced (45%, NOT 0/20 as hypothesized); basin robust to 4/4 entropy estimators
- C57: S1 SHARP BASIN-INDUCTION TRANSITION at n=340 (0.480→0.600), n_thresh_50=380; S2 NO THRESHOLD (max=0.28, CROSS-SEED UNIQUENESS); S3 ROBUST 92-100%; mechanism: S1 std(H5-H6) discrete jump 0.011→0.050 at n=340
- C58: 3-ZONE SNR CLASSIFIER PERFECTLY explains C57 cross-seed uniqueness: S1 SNR=0.049 RELIABLY-INDUCIBLE, S2 SNR=0.989 GRAY-ZONE-NEGATIVE, S3 SNR=0.925 GRAY-ZONE-POSITIVE; 8/8 hypotheses PASS
- C59: SKEW SIGN RULE on GRAY-ZONE seeds (S2 mu=-0.034→skew=-0.082; S3 mu=+0.030→skew=+0.495); KURTOSIS 6/n formula matches iid 12/12 cells within 0.5; GRAY-ZONE pair HIGHLY SEPARABLE on skew (z=10.5) and kurtosis (z=4.5); C58 3-zone INVARIANT for binary basin classification; AR(1) kurtosis deviation kernel-class diagnostic for C30-C34

## Active hypotheses (last run)
C59 hypothesis test: H1 PASS (S2/S3 skew sign rule on GRAY-ZONE seeds); H2 PASS 12/12 (iid kurtosis 6/n formula on all (sname, n_target) cells); H3 PASS (C58 3-zone invariant under higher moments for binary basin); H4 PASS (GRAY-ZONE pair separable on skew z=10.5 AND kurtosis z=4.5); H5 PASS (SNR minimal sufficient for C57 binary verdict); H6 PASS (AR(1) kurtosis deviation |delta_kappa|>0.10 on every seed); H7 PASS (bootstrap SE within theoretical bounds sqrt(6/N) and sqrt(24/N))

## Frontier status
Frontier: NEXT is C59->C60; the C59 worklog proposed:
- (i) wire C59 higher-order-moment channels into rlvr-audit CLI: report (skew, kurtosis, SNR) per (seed, prompt) cell
- (ii) explore the C59 SKEW-SIGN RULE on other within-step contrasts (t=3 vs t=7, t=4 vs t=6) to test if the sign rule generalizes beyond the (5,6) basin axis
- (iii) investigate the C59 AR(1) kernel diagnostic combined with the C30-C34 kernel identification: can a single kurtosis-vs-gamma sweep identify the kernel class of a real policy?
- (iv) M3/M5/M9 paper-phase work

## Files modified this run
- experiments/run-59_c59_higher_order_moments.py (new)
- experiments/run-59.log
- outputs/run59_c59_higher_order_moments.jsonl (12 records)
- equations.md (row #59)
- strategies.md (row #44)
- experiments/worklog.md (Run 59)
- autoresearch_research.jsonl (run-59 record)
- autoresearch_research.md (RESUMED-16 entry)
- strategy_graph.jsonl (N58->N59 edge + N59 node)
- autoresearch_research-dashboard.md (this file)

**Latest:** 38-factor methodology corollary closed (+HIGHER-ORDER MOMENTS OF BOOTSTRAP ENTROPY-DIFFERENCE DISTRIBUTION); C59 promotes the SKEWNESS, KURTOSIS, AND SIGN-FLIP RATE of the bootstrap entropy-difference distribution D_n = H[p5_boot] − H[p6_boot] to free variables on the C58 3-zone SNR classifier conifold. PRIMARY FINDINGS: (a) SKEW SIGN RULE — skew has SAME SIGN as mu_diff on GRAY-ZONE seeds (S2 mu=-0.034→skew=-0.082; S3 mu=+0.030→skew=+0.495); (b) KURTOSIS 6/n FORMULA matches iid synthetic on 12/12 cells; (c) GRAY-ZONE pair (S2/S3) HIGHLY SEPARABLE on skew (z=10.5) and kurtosis (z=4.5) axes; (d) C58 3-ZONE CLASSIFIER INVARIANT under higher-order moments for the binary basin/no-basin classification; (e) AR(1) KERNEL-CLASS DIAGNOSTIC: AR(1)-correlated bootstrap (gamma sweep 0→0.75) shows kurtosis deviation > 0.10 on every seed — INDEPENDENT kernel-class diagnostic for the C30-C34 kernel identification problem. 7/7 hypotheses PASS.
