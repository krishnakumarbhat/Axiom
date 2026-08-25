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
