# Autoresearch Research Dashboard: invariant-metric-pathology

**Runs:** 55 | **Kept:** 55 | **Discarded:** 0 | **Crashed:** 0
**Baseline:** novelty_score: 50.0pts (#1)
**Best:** novelty_score: **99.0pts** (#25-#55, +98.0%)

## Recent frontier expansion (last 6 runs)
- #50: C50 K-Hierarchy Refinement Test — K=3 == K=4 EXACTLY (merge invariance), K=5 < K=4 (split penalty); 29-factor
- #51: C51 Within-LATE Locus Mechanism — FREQUENCY-hypothesis REFUTED; 30-factor (NEGATIVE-RESULT-CHAPTER)
- #52: C52 Divergence-Metric Free Variable — PARTIAL invariance (6/7 metrics invariant, TVD 1-seed flip on S3); 31-factor
- #53: C53 TVD-vs-JSD Flip Localization — SAMPLE-SIZE-BOUNDED STRUCTURAL DECOMPOSITION (scale=20 transition on S3); 32-factor
- #54: C54 Per-Seed Sample-Size Scaling — S1+S2 STABLE-NO-FLIP, S3 boundary-basin with scale=10 transition; 33-factor
- #55: C55 Seed-Basin Mechanism — sign(H_solved[5]-H_solved[6])>0 characterizes basin; perfect 1-to-1 with C52 flip; 34-factor

## Key structural findings (last 5 runs)
- C50: K=3 optimal refinement; K=4 == K=3 merge; K=5 split penalty; locus position encodes later bin index
- C51: FREQUENCY-hypothesis REFUTED; C50 locus is bin-boundary geometric artifact (log 2 saturation)
- C52: 6/7 metrics invariant on all 3 seeds; TVD 1-seed narrow-margin flip on S3 (margin 0.037); all metrics saturate at C51 bin-boundary step
- C53: SAMPLE-SIZE-BOUNDED STRUCTURAL — synthetic x20 reaches 99% bootstrap recovery on S3-shape distribution; entropy NECESSARY but NOT SUFFICIENT
- C54: S1+S2 STABLE-NO-FLIP (no flip in empirical TVD/JSD locus); S3 STRUCTURAL-FORCED-FLIP transition at scale=10; seed-conditional basin
- C55: sign(H_solved[5]-H_solved[6])>0 PERFECTLY characterizes the boundary basin (1-to-1 with C52 flip); early-stopping REFUTED as basin mechanism (truncation counterfactual); synth iid-on-policy t-flat ratio 9.4x

## Active hypotheses (last run)
All 7 hypotheses: H1-H5 PASS; H6 NEGATIVE-RESULT-CHAPTER (early-stopping NOT the basin mechanism); H7 PASS (real/synth ratio > 5x)

## Frontier status
Frontier: NEXT is C55->C56; the C54 worklog also proposed:
- (i) Hellinger/Renyi narrow-margin extension on S3
- (iii) investigate WHY S3 SOLVED distribution has higher entropy at t=5 than t=6
- (iv) M3/M5/M9 paper-phase work

## Files modified this run
- experiments/run-55_c55_seed_basin_mechanism.py (new)
- experiments/run-55.log
- outputs/run55_c55_seed_basin_mechanism.jsonl (4 records)
- equations.md (row #55)
- strategies.md (row #54)
- experiments/worklog.md (Run 55)
- autoresearch_research.jsonl (run-55 record)
- strategy_graph.jsonl (N54->N55 edge + N55 node)

**Latest:** 34-factor methodology corollary closed (+WITHIN-STEP ENTROPY-STRUCTURE x EARLY-STOPPING DECOMPOSITION); C55 promotes the WITHIN-STEP ENTROPY-STRUCTURE axis (H_solved[t], H_unsolved[t]) AND the EARLY-STOPPING DYNAMICS axis (t_stop distribution, length-conditioned entropy profile) to JOINT free variables on the C54 conifold. PRIMARY FINDING: the C54 boundary basin IS STRUCTURALLY characterized by sign(H_solved[5]-H_solved[6])>0 -- perfect 1-to-1 correspondence with the C52 narrow-margin TVD-vs-JSD flip on every seed (S1: F==F, S2: F==F, S3: T==T). SYNTHETIC NULL: under iid-on-policy, H_solved[t] is t-FLAT (range=0.0054, synth_diff[5,6]=-0.0019); real policies show STRUCTURAL time-dependence (max_real_diff=0.0337, ratio real/synth=9.4x). TRUNCATION COUNTERFACTUAL (NEGATIVE-RESULT-CHAPTER): truncating SOLVED trajectories at median_t_stop does NOT change basin status on any seed (S1 -0.0023=orig, S2 -0.0337=orig, S3 +0.0302=orig); EARLY-STOPPING IS NOT THE BASIN MECHANISM. 7-hypothesis test: 6 PASS + 1 NEGATIVE-RESULT-CHAPTER (H6 truncation test REFUTED). Basin is a STRUCTURAL PROPERTY of the per-step SOLVED entropy profile, not of trajectory length distribution.
