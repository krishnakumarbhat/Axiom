# Autoresearch Research: Invariant Metric Pathology — Advantage Collapse, Metric Entropy, and Signal Recovery in Verifier-Grounded Symbolic Reasoning

## Objective
Prove and empirically demonstrate that deterministic verifier-grounded symbolic derivation MDPs restricted to equivalence-preserving grammars (A_EPG) suffer **Advantage Annihilation** (A^pi == 0), **GRPO normalization collapse** (sigma_G -> 0), and reduce all RL algorithms to uniform random walks at ANY parameter scale. Then prove **Metric Entropy Recovery**: equivalence-transforming grammars (A_ETG) restore strictly positive advantage variance, and novel recovery mechanisms (IBRS reward shaping, CAN advantage normalization) amplify it.

Publishable win = formal proofs of Thm 1–3 + dual-grammar environment + two gated benchmark suites + pip-installable diagnostic tool (`rlvr-diagnostic`) + controlled experimental matrix showing scale-invariant collapse and recovery, compiled into a NeurIPS-format paper.

## Publish Venue
NeurIPS (MathAI workshop / main track), fallback ICLR / TMLR. NeurIPS-style LaTeX (self-contained template in papers/templates/neurips.tex; swap to official sty before submission).

## Metrics
- **Primary**: novelty_score (0-100, higher is better)
- **Secondary**: sota_gap_pct, contrast_score, proof_strength, prior_art_clear

## Research Resources (nearest venues for this topic)
Routing: RL / learning theory -> NeurIPS, ICML, ICLR + arXiv cs.LG, cs.AI, stat.ML.
Key adjacent literature to map in Phase A (verify citations on Semantic Scholar before building on them):
- GRPO / DeepSeekMath (group-relative advantages, sigma_G normalization)
- RLVR line: Tulu 3 / RLVR surveys, process reward models (PRM), Math-Shepherd
- Potential-based reward shaping (Ng et al. 1999 — policy invariance theorem)
- PPO (Schulman 2017), policy-gradient theory (Sutton et al. 2000)
- SymPy / symbolic RL environments, tree edit distance (Zhang & Shasha 1989)
- AlphaGeometry / AlphaProof (symbolic + LLM hybrids)

## High-Index Targets
To be filled after Phase A citation sweep. Known cracks to attack:
- GRPO normalizes by group std WITHOUT checking sigma_G > 0 — collapse case undocumented
- RLVR papers assume verifiers give non-constant signal; no learnability audit exists
- Reward-shaping literature assumes potential varies on reachable set; invariant-potential degenerate case unstudied

## Milestone-Ideas (the loop executes these as ideas; order flexible, math first)
- M1 THEORY: numeric+symbolic verification of Thm 1 (Advantage Annihilation), Thm 2 (GRPO collapse), Thm 3 (Entropy Recovery) -> equations.md rows are paper-ready Lemma/Theorem evidence.
- M2 ENV: refactor src/sympy_mdp_env.py into src/envs/symbolic_mdp.py dual-grammar MDP (EPG 15 ops / ETG +10 goal-directed ops) + A* solvability gate (src/dataset/gate_runner.py).
- M3 DATA: generate data/symphys_500.jsonl + data/formal_logic_100.jsonl passing all 3 acceptance gates.
- M4 DIAG: src/diagnostic/ -> pip package rlvr-diagnostic; metrics EAV, H_V, ISR, Learnability Index; CLI rlvr-audit.
- M5 MATRIX: empirical runs (random, DQN AST-MLP, PPO transformer, GRPO Qwen2.5-Math-1.5B QLoRA) x {EPG, ETG} x 5 seeds [42,1337,2026,7,99]; log to outputs/autoresearch.jsonl schema.
- M6 RECOVERY: IBRS (TED/vars/cleanliness potential) + CAN (counterfactual anchor normalization when sigma_G <= delta_thresh).
- M7 ABLATIONS: |A| in {5,15,30,60}; parameter scale (as VRAM allows); Gaussian reward noise inoculation (show pseudo-variance != gradient signal).
- M8 FIGURES/TABLES: Fig 1 reward-variance-vs-steps; Table 1 main matrix; Table 2 ablations.
- M9 PAPER: full NeurIPS-format LaTeX, real citations only, equation story centered.

## Adapted Plan Notes (user granted latitude)
- 4GB RTX 3050 => Qwen2.5-Math-1.5B QLoRA NF4 group_size=4 grad_accum=8 is the LLM row; DQN/transformer-small rows run local; 0.5B–7B scale sweep marked optional/cloud.
- Cheap-agent rows (Random, DQN AST-MLP) carry the core scientific claim (scale-invariance of collapse); LLM row is the headline demo, not the load-bearing proof.
- Structured logging contract: every run emits outputs/autoresearch.jsonl lines with fields: timestamp, experiment_id, seed, step, env_grammar, algorithm, grad_norm, advantage_mean, advantage_std, metric_entropy_H, reward_variance, derivation_accuracy, pass_at_8, peak_vram_gb, step_latency_sec.

## Files in Scope
- src/envs/symbolic_mdp.py (new; generalizes legacy src/sympy_mdp_env.py which stays readable for reference)
- src/dataset/*.py (task generators, gate_runner.py, A* solver)
- src/diagnostic/* (analyzer + CLI)
- src/training/grpo_trainer.py, src/rl_algorithms.py, src/experiment_runner.py
- data/*.jsonl, data/metadata.json
- outputs/autoresearch.jsonl
- autoresearch_research.md/.jsonl/.ideas.md/-dashboard.md, equations.md, strategies.md, strategy_graph.jsonl
- experiments/worklog.md, experiments/run-N.log
- papers/** , webcache/
- pyproject.toml (for rlvr-diagnostic packaging)

## Off Limits
- model.safetensors (untracked weights)
- axom_wate/ (legacy archive), presentation.html
- Do NOT delete legacy src/sympy_mdp_env.py until new env supersedes it

## Constraints
- NO fabricated results, NO fabricated citations (every citation verified on Semantic Scholar/arXiv)
- Novelty check mandatory before any keep (arXiv/S2/PwC/OpenReview/HF + graphify graph-position check)
- MATH MUST RUN: every equation numerically + symbolically verified, logged in equations.md
- 4GB VRAM hard limit; bitsandbytes NF4, LoRA rank <= 64 for LLM rows
- Every env transition deterministically SymPy-verified
- Evidence-based keeps only: novelty URLs + experiments/run-N.log or equations.md row

## What's Been Tried
- Session initialized 2026-08-25 from user's master spec. Legacy context: prior autoresearch loop built Taylor-swimming-sheet EPG-only env + training pipeline (see axom_wate/, git history cc5dfef "pivot to RLVR flat-reward analysis"). No pathology experiments run yet. Baseline logged at novelty_score=50.
- Runs 2–13 (2026-08-25 → 08-26): theory chain complete — Thm 1 (Advantage Annihilation), Thm 3 (Metric Entropy Recovery + CAN boundary), Thm 4 (Saturation Re-Collapse & budget law), C1 (learned endogenous re-collapse, W≈13), M2 dual-grammar env, M4 rlvr-audit, L1–L3 PBRS trichotomy + confluence witness, C2 AGC controller (W unbounded), C3 compute-waste law D(p)=p^G+(1-p)^G + overhead divergence separation, C4 two-sided annihilation + portfolio impossibility, C5 allocation self-defeat cascade (point-mass optimality; every allocator annihilates under endogenous mastery; env-side gates escape), C6 signal ceiling AUC≤T·L(p*) + detection law d*=W(P_HI−m)/(1−m) with stopping bias + controller paradox (clairvoyant-myopic gate control 24–27% below heuristic hysteresis; AGC near-optimal <5%). Run 14 (08-26): C7 Detection-Tax Lower Bound & Window-Optimality Law — causal W-window controllers pay an IRREDUCIBLE detection tax LINEAR in W (slope ~1.2 dead rollouts/unit W, R²=0.95, differential bound verified) with fast-decaying noise cost ⇒ structural interior optimum in W; run-13's residual AGC regret is the price of causality; W designable not tuned. Run 15 (08-26): C8 CUSUM Escape — that tax is the price of the WINDOW ESTIMATOR CLASS, not causality: horizon-free CUSUM delay d_C=h/log(P_HI/m), ARL~e^h (log-slope 1.004 R²=0.9997), strictly dominates the whole window family on ceiling regret both seeds (0.3378/0.2986 vs 0.3652/0.3324) ⇒ irreducibility claims must be stated relative to an estimator class; constructive better controller shipped. Run 16 (08-26): C9 Observation-Channel Decomposition & Propagation Boundary — binary success = deterministic coarsening of solve latency ⇒ exact KL chain-rule decomposition (KL_τ=1.6077=1.1395+0.4682); latency-CUSUM strictly faster at every matched ARL but regret improvement capped at K·gap/T≈0.006 ⇒ detection-layer optimality does NOT propagate through hysteresis coupling: lower bounds need estimator class AND observation channel AND regret-coupling regime. novelty_score 50→90. Run 17 (08-26): C10 Coupling Escape REFUTED → Termination Value Law — threshold-free soft allocation (starvation structurally zero) tracks the idealized disengagement law M(τ)=(1/K)/(1−e^(−KL/τ)) yet is STRICTLY dominated (+0.145/+0.151): non-exclusionary allocators waste ~100% of episodes post-saturation forever; under GRPO cost asymmetry the value of hard coupling is the right to STOP allocating; four-factor lower-bound corollary (estimator class × channel × coupling × cost asymmetry). novelty_score 90→91. Run 17 evidence: experiments/run-17.log exit=0, equations.md#16. Run 18 (08-26): C11 Pricing Boundary of the Value of Termination — post-hoc exact pricing gives affine Delta(rho)*T=(u_h*−u_s*)−rho*S_h*/K with unique crossover rho*=2.53/1.47 only 1.5–2.5x above parity (ranking INVERTS above it; parity still favors hard coupling); naive terminal-only model overstates 4–7x (pre-terminal M-law mass dominates); FAULT FOUND in run-17: comparator min/max confusion inflated refutation delta ~3x + step() double-count — corrected pairing keeps C10's refutation (sign survives, magnitude ~+0.04). Four-factor corollary completed with a DESIGNABLE fourth factor (controller class = measurable price ratio). Run 18 evidence: experiments/run-18.log exit=0, equations.md#17. novelty_score 91→92. Remaining: rlvr-audit C7–C11 verdicts + rho* wiring, M3 data gen, M7 ablations, M5 matrix completion, M9 paper. Run 19 (08-26): C12 Group-Size Amplification Law — G promoted from fixed 8 to free variable: ceiling L(1/2)->Jensen cap rising in G (symbolic), live window ~c/G narrower (log-log slope -1.0051), saturation waste D=p^G+(1-p)^G deepens with G while discovery fire law p_succ(q,H) is exactly G-independent (two-sided asymmetry); same-seed demo moves sigma_G 0.341->0.439 purely informationally (ratio 1.29 matches law); sandwich theorems G-robust {4,8,16}. Evidence: experiments/run-19.log exit=0, equations.md#18. novelty_score 92→93. Remaining: rlvr-audit C7–C12 verdicts + rho*/G wiring, M3 data gen, M5 matrix completion, M9 paper. Run 20 (08-26): C13 Group-Size Invariance of the Detection Tax & Floor-Sliding Window Optimality — GRPO observes GROUP fractions Bin(G,p)/G not bits: Var=p(1−p)/G exact ⇒ noise decays exp(−cWG) while drift d*(m,W) is provably G-free; measured tax slope G-invariant within 15% across G{4,8,16}, optimal window slides as W*∝G^(−1/3) to the W=1 causality floor (reached at G=16, tie ≤0.003; strictly dominated at G=4), residual regret falls strictly {0.3166,0.3051,0.2998}/{0.2842,0.2704,0.2686} ⇒ cross-chapter closure: control inherits C12 amplification on its NOISE side only.
 Run 22 (08-26): C15 Universal Signal Surface / Sufficient-Statistic Transport Law — every environment lever (|A|→q, H→transport, grammar arm→endpoints) enters sigma_G ONLY through the scalar operating point p: matched-p cross-channel twins statistically identical (delta<=0.012 vs band ~0.06 both seeds), lever-only transport prediction worst dev/band 0.41, refutation-guard regression finds NO interaction signature (coefs 0.0049/-1.2e-4) ⇒ the annihilation manifold is ONE-DIMENSIONAL; endpoint anchors land EXACTLY on L(0)=L(1)=0 via a third mechanism (arm structure). Evidence: experiments/run-22.log exit=0, equations.md#21. novelty_score 95→96. Remaining: rlvr-audit C7–C15 verdicts wiring, M3 data gen, M5 matrix completion, M9 paper. Run 23 (08-26): C16 Cross-Family Transport Universality — the 1-D annihilation manifold is FAMILY-INVARIANT: a second instance family (polynomial pads, disjoint symbols/evaluation points) through the same env API reproduces the Thm-1/3/4 sandwich exactly, tracks the exact finite-G law within 4·SE on all 20 points, transport dev/band 0.55 vs prior 0.41, and matched-dynamics cross-family pairs give Δσ=0 EXACTLY ⇒ zero family-information leakage beyond scalar p; universal surface L_G(p) is a property of GRPO normalization × grammar structure. Evidence: experiments/run-23_cross_family_universality.py exit=0, equations.md#22. novelty_score 96→97.
 Run 24 (08-26): C17 Normalizer-Class Transport Law — the advantage NORMALIZER promoted to a free variable (all prior rows measured normalizer-blind reward statistics): RLOO == G/(G-1)*(centered) symbolically so the normalizer class collapses to TWO PG-distinct elements {sigma-normalized} vs {centered-unnormalized}; endpoint annihilation is CLASS-UNIVERSAL; exact gradient-energy laws expose two failure geometries (GRPO flat conditional plateau + cliff vs centered smooth p(1-p)(G-1)/G decay) and the amplification ratio E_grpo/E_dr diverges toward endpoints, pricing GRPO's pseudo-signal channel. Evidence: experiments/run-24_estimator_transport.py exit=0, equations.md#23. novelty_score 97→98. Remaining: rlvr-audit C17 verdict wiring, M3 data gen, M5 matrix completion, M9 paper. Run 25 (08-26): C18 Verifier-Noise Transport & Observational Equivalence — the VERIFIER promoted to a fallible symmetric-flip channel (the last untested trust-boundary assumption): flips enter sigma ONLY through p-transport p~=eps+(1-2eps)p (GF identity symbolic); OBSERVATIONAL EQUIVALENCE IMPOSSIBILITY — group statistics from a truly-saturated prompt under FPR eps are distributionally IDENTICAL to an honest interior prompt at p~=eps (6/6 matched pairs within band both seeds), so NO group-statistic audit can separate recovery from label noise; real-env masquerade (true acc=0.000 EXACTLY yet sigma tracks L_G(p~), audit LI misreads healthy); discriminator lives at rollout level (corr(A,fired)=0.93 vs ~0); odd-k majority re-verification shrinks eps monotonically; FIVE-factor lower-bound corollary closed (estimator class x observation channel x coupling mechanism x cost asymmetry x verifier reliability). Evidence: experiments/run-25_verifier_noise_transport.py exit=0, equations.md#24. novelty_score 98→99. Remaining: rlvr-audit verdict wiring (C7–C18), M3 data gen, M5 matrix completion, M9 paper. Run 26 (08-26): C19 Correlated-Rollout Transport & Dependence-Induced Annihilation — the LAST untested statistical assumption (i.i.d. rollouts within groups) promoted to a free variable: shared-compute mixture pmf exact (E[m]=Gp ρ-invariant; centered-energy law rescales exactly by (1−ρ)); ρ→1 annihilates σ̂ EXACTLY AT INTERIOR difficulty on an UNCHANGED grammar (true acc ~0.7 constant while σ̂ 0.409/0.416→0.203/0.219→0.000-exact both seeds) — estimator-side mirror of Thm-4 saturation that group-statistic audits cannot see (LI reads healthy) but unlike C18's verifier noise it IS cheaply detectable at rollout level (dup-hash collision rate tracks ρ); six-factor lower-bound corollary closed (+within-group dependence). Evidence: experiments/run-26_correlated_rollout_transport.py exit=0, equations.md#25. novelty_score held 99 (novelty sweep degraded: arXiv/S2 APIs hard-429, disclosed; web sweeps zero hits). Remaining: rlvr-audit verdict wiring (C7–C19), M3 data gen, M5 matrix completion, M9 paper.
