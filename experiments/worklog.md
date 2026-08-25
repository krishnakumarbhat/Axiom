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
