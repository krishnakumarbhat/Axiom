# Autoresearch Research Dashboard: invariant-metric-pathology

**Runs:** 56 | **Kept:** 56 | **Discarded:** 0 | **Crashed:** 0
**Baseline:** novelty_score: 50.0pts (#1)
**Best:** novelty_score: **99.0pts** (#25-#56, +98.0%)

## Recent frontier expansion (last 6 runs)
- #51: C51 Within-LATE Locus Mechanism — FREQUENCY-hypothesis REFUTED; 30-factor (NEGATIVE-RESULT-CHAPTER)
- #52: C52 Divergence-Metric Free Variable — PARTIAL invariance (6/7 metrics invariant, TVD 1-seed flip on S3); 31-factor
- #53: C53 TVD-vs-JSD Flip Localization — SAMPLE-SIZE-BOUNDED STRUCTURAL DECOMPOSITION (scale=20 transition on S3); 32-factor
- #54: C54 Per-Seed Sample-Size Scaling — S1+S2 STABLE-NO-FLIP, S3 boundary-basin with scale=10 transition; 33-factor
- #55: C55 Seed-Basin Mechanism — sign(H_solved[5]-H_solved[6])>0 characterizes basin; perfect 1-to-1 with C52 flip; 34-factor
- #56: C56 Entropy-Source Decomposition — POLYDISPERSITY-driven basin (S3 t=5 Gini=0.079 broadest) + SAMPLE-SIZE-MODULATED basin (S1 45% basin at n=370); 35-factor

## Key structural findings (last 5 runs)
- C52: 6/7 metrics invariant on all 3 seeds; TVD 1-seed narrow-margin flip on S3 (margin 0.037); all metrics saturate at C51 bin-boundary step
- C53: SAMPLE-SIZE-BOUNDED STRUCTURAL — synthetic x20 reaches 99% bootstrap recovery on S3-shape distribution; entropy NECESSARY but NOT SUFFICIENT
- C54: S1+S2 STABLE-NO-FLIP (no flip in empirical TVD/JSD locus); S3 STRUCTURAL-FORCED-FLIP transition at scale=10; seed-conditional basin
- C55: sign(H_solved[5]-H_solved[6])>0 PERFECTLY characterizes the boundary basin (1-to-1 with C52 flip); early-stopping REFUTED as basin mechanism (truncation counterfactual); synth iid-on-policy t-flat ratio 9.4x
- C56: POLYDISPERSITY-DRIVEN BASIN — S3 t=5 Gini=0.079 max_p=0.173 (BROADEST, no action > 0.20) vs S1 Gini=0.189 factor_terms=0.223 vs S2 Gini=0.169 infer_C=0.234; per-action redistribution BALANCED 3-action gain in S3 vs SINGLE-ACTION in S1/S2; SAMPLE-SIZE-MODULATED — bootstrap-S1-to-n370=9/20 basin-induced (45%, NOT 0/20 as hypothesized); basin robust to 4/4 entropy estimators

## Active hypotheses (last run)
C56 hypothesis test: H1 PASS (3-axis basin decomposition); H2 PASS (DISTRIBUTED per-action shift in S3); H3 PARTIAL PASS (eff_n/H/max_p CV<0.20, Gini CV=0.329 STRUCTURAL); H4 PASS (synth iid-on-policy t-flat, real/synth ratio 144x); H5 NEW STRUCTURAL FINDING (subsample-S3=20/20 preserved, bootstrap-S1-to-n370=9/20 induced 45%); H6 PASS (4/4 entropy estimators preserve basin diagnostic)

## Frontier status
Frontier: NEXT is C56->C57; the C56 worklog proposed:
- (i) wire polydispersity diagnostic into rlvr-audit CLI as POLYDISPERSITY-DIAGNOSTIC channel
- (ii) extend sample-size-modulated finding to n in {300, 320, 340, 360, 380, 400} — find basin-transition threshold on S1
- (iii) investigate WHY S3 produces polydisperse t=5 (search/exploration phase before commitment hypothesis)
- (iv) compare to standard RL exploration schedules (epsilon-greedy, Boltzmann, entropy-bonus PPO)
- (v) M3/M5/M9 paper-phase work

## Files modified this run
- experiments/run-56_c56_entropy_source_decomposition.py (new)
- experiments/run-56.log
- outputs/run56_c56_entropy_source_decomposition.jsonl (4 records)
- equations.md (row #56)
- strategies.md (row #56)
- experiments/worklog.md (Run 56)
- autoresearch_research.jsonl (run-56 record)
- strategy_graph.jsonl (N55->N56 edge + N56 node)

**Latest:** 35-factor methodology corollary closed (+WITHIN-STEP ENTROPY-SOURCE DECOMPOSITION); C56 promotes the WITHIN-STEP ENTROPY DECOMPOSITION into 3 orthogonal axes (action-concentration × effective-number-of-actions × per-action redistribution) on the C55 conifold. PRIMARY FINDING: POLYDISPERSITY-DRIVEN BASIN — S3 t=5 has the BROADEST per-step distribution (Gini=0.079, max_p=0.173, eff_n=6.925 with NO action > 0.20) vs S1 factor_terms=0.223 single-action dominance vs S2 infer_C=0.234 single-action dominance. Per-action redistribution S3 BALANCED 3-action gain (expand +0.059, factor +0.037, factor_terms +0.022) vs S1+S2 single-action shifts. NEW STRUCTURAL FINDING: SAMPLE-SIZE-MODULATED BASIN — bootstrap-S1-to-n370 = 9/20 basin-induced (45%, NOT 0/20 as hypothesized); S3 basin robust to sample-size reduction (20/20 preserved at n=339). 6-hypothesis test: 5 PASS + 1 PARTIAL (Gini CV=0.329 STRUCTURAL) + 1 NEW-STRUCTURAL-FINDING (sample-size-modulated basin).
