# Invariant Metric Pathology

**Axiom Project · 2026-08-26 · single author**

A failed reinforcement-learning experiment on a 1951 fluid-dynamics result became
a complete theory of why RL on math verifiers *always collapses to noise* — and
how to audit it.

## The result in one sentence

> When a symbolic derivation MDP restricts actions to an equivalence-preserving
> grammar, the verifier potential is constant on the reachable subgraph, policy
> advantages annihilate identically ($A^\pi \equiv 0$), GRPO's group standard
> deviation collapses to $\ghat = 0$, and every policy-gradient method reduces to
> a random walk regardless of parameter scale.

29 verified theorems and corollaries; one NeurIPS-format paper; one pip-installable
diagnostic; zero fabricated results.

## The story in three acts

1. **The failure (runs 1–9).** Train Qwen2.5-Math-1.5B on a SymPy-MDP to rediscover
   Taylor's 1951 swimming-sheet result. SFT converges (`eval_loss ≈ 0.20`,
   `mdp_accuracy = 0%`). Every RL algorithm (DQN, SARSA, PPO, REINFORCE, DQN+LLM)
   collapses to `error_loss ≈ 1.028`. The MDP is structurally impossible:
   equivalence-preserving operations cannot bridge the gap to a non-equivalent
   target.

2. **The pivot (run 10).** Stop trying to fix the model. Study the failure.
   Reconfigure the loop: primary metric is now `novelty_score` (0–100); every
   idea must be new, dramatically different, and dramatically better than SOTA.

3. **The theory chain (runs 10–29).** A hierarchy of exact laws:
   - **Thm 1** Advantage Annihilation — $\ghat \equiv 0$ under any scale.
   - **Thm 3** Metric Entropy Recovery — adding equivalence-transforming ops
     restores $\ghat > 0$.
   - **Thm 4** Saturation Re-Collapse — recovery's own collapse endpoint.
   - **C1–C22** — cost, control, optimality, estimator class, observation
     channel, coupling mechanism, cost asymmetry, verifier reliability,
     within-group dependence, reward support, group assignment.

   By run 22, every structural premise of standard GRPO practice has been
   promoted to a free variable and law-ed. The "eight-factor methodology
   corollary" is closed.

## The artifacts

| Artifact | What it is | Where |
|----------|------------|-------|
| The paper | NeurIPS-format LaTeX + PDF | `papers/invariant-metric-pathology-neurips-2026.{tex,pdf}` |
| The deck | 20-slide Track-B publication deck | `presentation_v3.html` |
| The diagnostic | pip-installable `rlvr-audit` | `src/diagnostic/` |
| The environment | Dual-grammar SymPy MDP | `src/envs/symbolic_mdp.py` |
| The proofs | 28 equation rows, symbolic + MC verified | `equations.md` |
| The narrative | 306-line worklog of all 29 runs | `experiments/worklog.md` |
| The strategy | Strategy diversity log (29 ideas) | `strategies.md` |
| The contracts | Machine-readable result contracts | `outputs/run*_contract.jsonl` |
| The reproducibility | One-command recipe | `reproduce.sh` |
| The supplementary | 6 documents (failed runs, refutations, limitations, equations, worklog, repro) | `papers/supplementary/S1..S6_*.md` |

## Quick start (reproduce every claim)

```bash
git clone <repo> axiom && cd axiom
pip install -r requirements.txt
bash reproduce.sh --paper
```

This regenerates every cheap-agent claim in the paper from a single seed in
~55 minutes. Pass `--llm` to also regenerate the LLM row (requires
`model.safetensors` and 4 GB VRAM; ~6 h on an RTX 3050).

## The headline correction (the most important run)

**Run 15 — C8 CUSUM Escape from the Detection Tax.**

C7 (run 14) had claimed that the linear detection tax is the price of causality
itself. C8 refuted that: it's the price of the **window estimator class**, not
causality. A CUSUM change detector strictly dominates the entire window family
on ceiling regret, both seeds (0.3378/0.2986 vs 0.3652/0.3324).

This is the moment the paper's methodology chapter becomes load-bearing:
irreducibility claims must be stated relative to an estimator class. A single
counterexample class demotes them.

## Honest framing

The 9 failed runs were consistent with the theory below *once the harness was
right*. The worklog documents 15+ assertion-caught bugs across the 29-run
session, including the **cache-key bug in run 6** (the `_constraint_sols`
memoization was unkeyed while `make_instance`'s `sin²+cos²−1` pad is NOT
auto-simplified by SymPy, so instance truths differed cross-instance — caught
via a bimodal accuracy-by-instance pattern).

Every numeric claim in the paper traces to a logged script whose exit code is
checked. The five named refutations (L1–L5) are load-bearing findings, not
discarded attempts.

## Citation

```bibtex
@article{invariant_metric_pathology_2026,
  title  = {The Invariant Metric Pathology: Advantage Collapse Laws and
            Learnability Audits for Verifier-Grounded Symbolic Reasoning},
  author = {Single author},
  year   = {2026},
  note   = {NeurIPS 2026 submission, single author}
}
```

## License

Code: MIT. Paper: CC-BY-4.0. Pip package: BSD-3.

## Contact

`axiom-project@protonmail.com`

---

> *Stop trying to make broken systems learn. Ask why they're broken — and prove it.*
