# Strategy Diversity Log

Hard-ban a thinking-mode category after 3 uses. Before each idea: check no same-category twin below.

| # | Strategy (mode × gap type × venue) | Category | Why new | Outcome | Status |
|---|-----------------------------------|----------|---------|---------|--------|
| 1 | formal-proof × structural-degeneracy-gap × NeurIPS | theory: grammar-level verifier invariance ⇒ deterministic per-instance collapse (not empirical data phenomenon) | prior art (arXiv:2605.21125, 2509.21880, AGPO) only analyzes zero-variance groups statistically; no MDP-level theorem tying collapse to action-grammar equivalence classes; recovery side (ETG/IBRS/CAN) unclaimed | run-1 VERIFIED: σ_G=0 exact, ∇J=0 scale-invariant, noise=pseudo-signal (equations.md#1) | keep (novelty 65) |
| 2 | formal-proof × environment-side-recovery-gap × NeurIPS | theory: recovery by changing action-grammar equivalence structure (A_ETG sound-inference ops), not by prompt selection or advantage reweighting; IBRS dense-signal + CAN anchor normalization with honest within-group impossibility boundary | all known fixes are data/algorithm-side (arXiv:2509.21880 entropy-guided shaping, 2606.10709 query recycling, EP-GRPO 2605.04960, prompt-replay 2603.21177); arXiv sweep empty for reward-shaping×equivalence-class / reward-invariance×PG / PBRS×symbolic | run-3 VERIFIED: ETG restores σ_G>0 strictly vs EPG control =0; IBRS dense signal; CAN between-group gap 2.07 (equations.md#2) | keep (novelty 70) |
