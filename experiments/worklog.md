# Worklog — Invariant Metric Pathology Research Session

(Prior autoresearch-loop entries preserved above/below the divider; this session starts at SETUP.)

---

## SESSION: invariant-metric-pathology (started 2026-08-25)

### Run 1: baseline setup — novelty_score=50 (keep)
- Timestamp: 2026-08-25
- What changed: session init on branch research/invariant-metric-pathology-2026-08-25; master spec decomposed into milestone-ideas M1–M9 (theory-first ordering); legacy EPG env confirmed reusable.
- Math: Thm 1–3 skeletons transcribed to equations.md backlog (unverified).
- Result: baseline novelty_score=50; proof_strength=10 (skeletons only), contrast_score unknown (no novelty sweep yet).
- Insight: existing sympy_mdp_env.py already implements the 15-op EPG grammar — M2 is a generalization, not a rewrite.
- Next: M1 verify Theorem 1 (Advantage Annihilation) numerically + symbolically.

### Run 2: M1/Thm1 Advantage Annihilation verified — novelty_score=65 (keep)
- Timestamp: 2026-08-25
- What changed: experiments/run-1_thm1_verification.py (+ run-1.log); equations.md row #1; strategy_graph N1→N2; strategies.md #1.
- Novelty check (Exa sweep): zero-variance GRPO collapse is documented as an EMPIRICAL phenomenon — arXiv:2605.21125 (Advantage Collapse in GRPO: Diagnosis and Mitigation), arXiv:2605.07689 (Gradient Starvation in Binary-Reward GRPO), arXiv:2509.21880 (zero-variance prompts), arXiv:2503.15952 (AGPO fix), arXiv:2203.07475 (Skalse et al., reward invariance). Kept at 65 by repositioning: our claim is STRUCTURAL (verifier invariant under equivalence-preserving grammar ⇒ reward constant on entire reachable set ⇒ collapse provable per-instance, every group, any algorithm/parameter scale) plus recovery program.
- Math (equations.md#1): [A] all 15 EPG ops proven equivalence-preserving symbolically (failed op=identity per env semantics; apart throws on multivariate → identity; nsimplify safe on exact rationals but flagged as float-hazard for the new env); [B] σ_G = 0.000e+00 exactly across seeds {42,1337}; [C] ‖∇J‖ = 0.000e+00 under parametric softmax policy (parameterization-invariance witness); [D] noise inoculation: σ_G(noisy)=8.1e-02 > 0 fires per-batch updates while ‖E_noise[∇Ĵ]‖ = 3.4e-09 ≈ 0 — pseudo-variance ≠ gradient signal.
- Result: Thm 1 VERIFIED numeric+symbolic. proof_strength 10→55. novelty_score 50→65 (keep).
- Insight: verifier can be evaluated numerically (single-point eval of lhs−rhs) instead of sp.simplify — ~100x faster rollouts, needed for M5 matrix scale.
- Insight: legacy env's nsimplify op is a float-coefficient hazard — the new src/envs/symbolic_mdp.py must define A_EPG over ops with symbolic-only semantics or validated equivalence closure.
- Next: Thm 2 (GRPO collapse ε-threshold analysis) + Thm 3 (ETG Entropy Recovery) verification; then M2 dual-grammar env refactor.

### Run 3: M1/Thm3 Metric Entropy Recovery verified — novelty_score=70 (keep)
- Timestamp: 2026-08-25
- What changed: experiments/run-3_thm3_recovery.py (+ run-3.log); equations.md row #2; strategy_graph N3 (N2→expanded); strategies.md #2.
- Frontier expansion: N2 → N3. Chose recovery side over Thm 2 because recovery is the differentiated contribution (collapse side already structurally proven in run-1; Thm 2 is an ε-corollary, deferred).
- Novelty check (arXiv sweep, https export API): algorithm/data-side fixes exist — 2509.21880 (entropy-guided advantage shaping on zero-variance prompts), 2606.10709 (zero-variance query recycling), EP-GRPO 2605.04960, prompt-replay 2603.21177, AGPO 2503.15952 — but ENVIRONMENT-side recovery via action-grammar equivalence structure: zero hits (reward-shaping×equivalence-class, reward-invariance×PG, PBRS×symbolic all empty).
- Math (equations.md#2): [A] ETG op infer_C solution-set-preserving proven symbolically (unique degree-1 root of constraint, resid≡0 after substitution); EPG ops value-preserving numerically on 3 instances; [B] EPG control arm σ_G=0 exactly (annihilation persists); [C] ETG arm σ_G=4.91e-01/4.64e-01 >0 strictly, success 59%/69%, adv_std≈1.0, seeds {42,1337}; [D] IBRS Φ=−clip(err): Var[F]=1.84e-02>0 dense signal where terminal-only var=0; [E] CAN honest-boundary finding.
- Insight (self-correction, logged per no-fabrication rule): within-group advantage variance is UNRECOVERABLE from identical returns under ANY shift-scale normalization — first CAN draft asserted otherwise and the experiment refuted it. Theorem restated to provable form: CAN's value is BETWEEN-group ordering under σ_G≤δ (gap 2.065 vs GRPO's exactly 0). This boundary result is itself paper material (negative result clarifies what anchor normalization can/cannot do).
- Debug trail: two real bugs caught by assertions before green — verifier missed x substitution (free symbol → fallback err=10); multiplicative padding made instances j∈{0,2} have truth T/2 ≠ global target (verifier now evaluates vs instance-specific constraint-pinned truth).
- Result: Thm 3 VERIFIED numeric+symbolic. proof_strength 55→75. novelty_score 65→70 (keep).
- Next: Thm 2 ε-corollary verification (quick); then M2 dual-grammar env refactor (src/envs/symbolic_mdp.py) — note run-3's infer_C pattern is the template for A_ETG ops with validated solution-set closure.

### Run 4: M1/Thm4 Saturation Re-Collapse & Grammar Budget Law verified — novelty_score=72 (keep)
- Timestamp: 2026-08-25
- Frontier expansion: N3 → N4. Chose the self-defeat dynamics of recovery over M2 refactor: Thm 3 left recovery looking strictly good; proving recovery has its own collapse endpoint completes the theory triad and is a stronger paper claim than env engineering (deferred to next run).
- Novelty check (Exa/arXiv sweep): saturation-side zero-variance IS documented empirically — arXiv:2604.18493 "Too Correct to Learn" (saturated reasoning data), 2606.05800 SALT, 2602.14872 implicit curriculum, MDP-GRPO ACL2026 — all DATA/ALGORITHM-side fixes. Zero hits for: grammar-level structural account of p→1 re-collapse, sound-op composition closure, empowerment-budget law. Kept by repositioning phenomenon→structure (same move as run-2).
- Math (equations.md#3): [A] exact finite-G law E[σ̂](p)=Σ_m C(G,m)p^m(1−p)^(G−m)√((m/G)(1−m/G)), MC match 4.25e-03; NEW FINDING: Jensen low-bias vs population √(p(1−p)) max=0.1005 at G=8, worst near endpoints → practical collapse region WIDER than population law suggests (paper-worthy in itself); symbolic d/dp[p(1−p)]=1−2p unique crit p*=1/2; [B] composition closure: chained infer ops == unique joint-system solution, residuals r1=r2≡0 symbolically; [C] three-arm sandwich seeds {42,1337}: EPG σ=0 / gated σ=0.41>0 / over-empowered σ=0 EXACTLY at p=1.000; [D] budget law match 2.00e-03, peak interior.
- Debug trail (assertion-caught pre-green): (1) compared across-group std of group MEANS instead of within-group std of individual rewards; (2) positive=True on C excluded the negative true root from sp.solve (run-3's cousin bug); (3) tie-order bug in argmax assertion. Also hit a perf wall (~SymPy evals per step) fixed by memoized num_err/solve_C.
- Result: Thm 4 VERIFIED numeric+symbolic. proof_strength 75→85. novelty_score 70→72 (keep).
- Insight: the exact finite-G law + Jensen bias belongs in the diagnostic package (M4): rlvr-audit should flag prompts near BOTH endpoints using the exact law, not the naive population formula.
- Next: M2 dual-grammar env refactor (src/envs/symbolic_mdp.py) with gated-ETG budget mechanism built in (infer_C applicability = f(err, θ)); then M5 cheap-agent matrix rows carry Thm 4's re-collapse empirically.

### Run 5: M2 dual-grammar env implemented + validated — novelty_score=72 held (keep)
- Timestamp: 2026-08-25
- Frontier expansion: N4 → N5. Chose M2 env refactor over new theory: the triad is proven; the artifact that carries M5 (and the paper's empirical section) was the bottleneck.
- What changed: src/envs/symbolic_mdp.py (DualGrammarSymbolicMDP: A_EPG 6 value-preserving ops, A_ETG infer_C gated by θ, fast numeric verifier, collect_group GRPO interface, session-contract log records); experiments/run-5_env_validation.py (+ run-5.log); equations.md row #4; strategy_graph N4→N5; strategies.md #4.
- Novelty check (arXiv export API): zero hits for GRPO×action-grammar / RL×equivalence-preserving environment / dual-grammar — environment-side contribution remains unclaimed territory.
- Math/validation (equations.md#4): [A] EPG ops value-preserving |dv|<1e-12 in new env; [B] infer_C unique root + resid≡0 symbolic on all instances; [C] three-arm sandwich through env API seeds {42,1337}: σ=0 exact / gated σ≈0.41 p≈0.70 / over-empowered p=1.000 σ=0 EXACT; [D] gate sweep: θ controls p monotonically, budget-law match 2.77e-03, interior peak.
- NEW FINDING (sharpens Thm 4): saturation re-collapse p=1 requires a RATIONAL policy that fires the always-applicable solver — uniform random actions cap at p=1−(6/7)^8≈0.707, so annihilation-at-saturation is policy-dependent. Theorem statement should condition over optimal/rational policies. Paper-worthy precision upgrade, caught by assertion before green.
- Debug trail: f-string bracket SyntaxError; missing symbol imports (x, C); wrong assertion direction in gate sweep (tighter θ ⇒ lower-or-equal p); rollout semantics fix for over_empowered arm.
- Result: exit 0. proof_strength 85→88. novelty_score held at 72 (artifact novelty, no new claim).
- Next: M3 data generation through the new env (symphys_500 + formal_logic_100 with A* solvability gate), or M5 cheap-agent matrix rows using this env directly.
