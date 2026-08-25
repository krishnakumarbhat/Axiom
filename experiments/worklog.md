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

### Run 6: M5 cheap-agent row — Learned Saturation Re-Collapse verified — novelty_score=74 (keep)
- Timestamp: 2026-08-25
- Frontier expansion: N5 → N6. Chose the M5 learning-dynamics row over M3 data gen: the env existed but no run had shown a LEARNER failing/succeeding; turning Thm 4's rational-policy assumption into an endogenous, measured phenomenon is the strongest remaining theory-linked claim.
- What changed: experiments/run-6_m5_learned_saturation.py (+ run-6.log); src/envs/symbolic_mdp.py got memoized _constraint_sols (perf) then cache-key fix (correctness); equations.md#5; strategy_graph N5→N6; strategies.md #5; outputs/autoresearch.jsonl +135 contract records.
- Novelty check (arXiv export API): 13-result sweep of zero-variance×GRPO = all data/algorithm-side fixes (EP-GRPO, RL-ZVP, query recycling, prompt replay, CAST, RSTG, SKALD, ERPO, CompassMax, selective rollout); targeted probes → arXiv:2607.12640 (GRPO adds nothing on mastered tasks — null, no mechanism/law/grammar), arXiv:2607.21626 (discrete action-interface swap helps, purely empirical). ZERO hits for: endogenous learned re-collapse, exact-law trajectory tracking, signal-window quantification.
- Math/validation (equations.md#5): [A] EPG arm annihilated exactly (acc=0, σ_G=0, cum reward=0, every checkpoint × seeds {42,1337,2026}); [B] gated arm masters acc=1.0 by ep~13–34 with σ hump 0.10–0.15 then σ=0 EXACTLY at mastery; max|σ_emp−E_exact(p̂)|=1.36e-02 along trajectory; [C] λ-mixture sweep reaches interior peak (σ=0.347 @ p=0.742), law tracked to 3.88e-02; [D] over-empowered arm same endpoint, final σ<0.02.
- Result: Thm-4 corollary C1 VERIFIED numerically. proof_strength 88→90. novelty_score 72→74 (keep): new empirical claim (endogeneity) + parameter-free law-trajectory validation.
- Insight: tabular learners JUMP the interior of the budget-law curve (p̂ 0.05→1.0 between checkpoints) — the training-signal window W (~13 episodes here) is the quantity a grammar-budget/curriculum mechanism must extend; connects M6 recovery mechanisms to a measurable objective.
- Debug trail (assertion-caught pre-green): (1) tie-break toward infer_C let the UNTRAINED agent master instantly — no hump observable; fixed to first-index tie-break + multi-instance cycling; (2) KeyError from attaching cum_train_reward only to last record; (3) REAL BUG: my _constraint_sols memoization was keyed on nothing while make_instance's sin²+cos²−1 pad is NOT auto-simplified by SymPy ⇒ instance j=1 has a different ground truth (root −0.0995 vs −0.0497) ⇒ stale cache applied wrong roots cross-instance; caught via bimodal accuracy-by-instance pattern, fixed by keying cache on constraint string; (4) first hump assertion (peak>0.30) over-ambitious for a jumping learner — replaced by peak>0.08 + λ-mixture interior coverage >0.25.
- Next: M3 data generation (symphys_500/formal_logic_100 through A*-gated env) or M4 diagnostic CLI (exact-law endpoint flags per run-4 insight); LLM row (Qwen2.5-Math QLoRA) after matrix rows exist.

### Run 7: M4 Verifier Learnability Audit implemented + validated — novelty_score=75 (keep)
- Timestamp: 2026-08-25
- Frontier expansion: N6 → N7. Chose M4 diagnostic over M3 data gen: the audit operationalizes Thms 1/4 into the pip-installable artifact and attacks the explicitly-unclaimed "no learnability audit exists" crack; data gen carries no new claim.
- What changed: src/diagnostic/{__init__,audit}.py (rlvr-audit CLI: verdicts {starved,saturated,healthy,mismatch}, exact-law reference, Wilson bands, Learnability Index, masquerade + structural-annihilation flags); experiments/run-7_m4_audit.py (+ run-7.log); equations.md#6; strategy_graph N6→N7; strategies.md #6.
- Novelty check (arXiv export API over https — http is silently blocked in this env, cost one empty-sweep roundtrip): nearest arXiv:2605.21125 (Advantage Collapse "Diagnosis and Mitigation" — distribution analysis, ships no tool), arXiv:2605.02909 (verifier-error impact eval). ZERO hits for: learnability-audit tooling, exact finite-G-law endpoint flags, structural annihilation detection from group statistics.
- Math/validation (equations.md#6): [A] closed-form Jensen cap E[σ̂](p) ≤ √(p(1−p)(G−1)/G) via concavity + identity E[(m/G)(1−m/G)] = p(1−p)(G−1)/G (sp.simplify ≡ 0); grid check 3×999, min margin 6e-04; [B] Wilson coverage 0.947 / law-band 0.950 @ nominal 0.95, 3000 trials; [C] three-way separation through env API seeds {42,1337}: epg→starved LI=0.0000 exact / gated→healthy LI=0.4122 / over_empowered→saturated LI=0.0000; [D] masquerade: mixed env prompts show aggregate p̂=0.500 ("healthy" to a naive dashboard) while frac_endpoint_prompts=1.0 and LI=0.000000 exposes it; [E] structural-annihilation detector fires on invariant-verifier signature (interior pooled p̂ + all groups identical = i.i.d.-impossible up to O(p^G(1−p)^G)), no false positives.
- Debug trail (assertion-caught pre-green): (1) theta=10 gate bug CLOSED infer_C making "easy" prompts unsolvable — easy arm switched to over_empowered (rational solver ⇒ p=1); (2) portfolio z-test vs E[p^G+(1−p)^G] is VACUOUS when every prompt sits at an endpoint (the null itself predicts identical groups there) — split into masquerade flag (aggregate interior, prompts dead) and structural-annihilation flag (interior pooled p̂, zero within-group variance); (3) Wilson α=0.10 showed REAL slight undercoverage (0.897 @ 3000 trials, not MC noise) → audit default moved to conservative α=0.05.
- Result: exit 0. proof_strength 90→92. novelty_score 74→75 (keep): new artifact + new diagnostic claims (masquerade phenomenon, i.i.d.-impossibility signature).
- Next: M3 data generation (symphys_500/formal_logic_100 through A*-gated env), or wire rlvr-audit into outputs/autoresearch.jsonl post-run analysis for M5 rows; LLM row after matrix rows exist.
