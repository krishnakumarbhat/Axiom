# Supplementary §S1 — Failed Engineering Runs

This document is the verbatim record of the nine engineering runs that started the project.
They are preserved here so reviewers can verify that (a) the failure was consistent with the
theory developed in the paper, and (b) every numeric claim in the paper traces to a logged
script. The originals are in `experiments/run-1.{py,log}` through `run-9.{py,log}`.

## Project context (Axiom, 2026-08-25)

- **Goal**: teach Qwen2.5-Math-1.5B (4-bit NF4, QLoRA) to rediscover G.I. Taylor's 1951
  swimming-sheet result — a waving sheet of amplitude $h_0$ swims at velocity $\propto h_0^2$.
- **MDP**: state = SymPy equation, actions = 15 discrete operations, max 15 steps.
- **Target**: $-h_0 \omega / (k \cosh k h_0)$.
- **Verifier**: SymPy exact equality.
- **Hardware**: RTX 3050, 4 GB VRAM, 8 h window per run.

## Phase 1 — SFT (runs 1–5)

| Run | Description | Outcome | Status |
|-----|-------------|---------|--------|
| R1  | Random baseline | `mdp_accuracy=0%`, `avg_reward=7.40` | keep |
| R2  | DQN, 15 episodes, high ε | `avg_reward=7.40` (≡ random) | discard |
| R3  | DQN, 30 episodes, 32-d feature encoding | `avg_reward=-16.28`, `error_loss=1.028` | discard |
| R4  | SFT, LoRA r=8, 1 epoch | `eval_loss=0.20`, `mdp_accuracy=0%` | keep |
| R5  | SFT, LoRA r=32, freeze embeddings, 3 epochs | `eval_loss=0.206` (plateau) | discard |

### Run 4 details (the kept SFT)

- 1071 synthetic samples (hydrodynamics + random step + SymPy syntax).
- `training_loss`: 2.70 → 0.5003.
- `eval_loss`: 0.76 → 0.20 (strong convergence).
- VRAM: 1616 MB. Time: 1871 s.
- `mdp_accuracy`: 0.0% — does not generalize to action selection.

### What SFT learned

SFT converges on token prediction. The model learns what a Taylor swimming sheet derivation
looks like. It does not learn how to pick the next SymPy op. The synthetic dataset teaches
step-by-step derivation using operations (solving for $A$, substituting $B=0$) that are **not
in the 15-action set**. The model learns the wrong action vocabulary.

## Phase 2 — RL (runs 6–9)

| Run | Description | `avg_reward` | `error_loss` | Status |
|-----|-------------|--------------|--------------|--------|
| R6 | DQN over SFT | −16.91 | 1.028 | discard |
| R7 | SARSA over SFT | −19.51 | 1.028 | discard |
| R8 | PPO over SFT  | −15.00 | 1.028 | discard |
| R9 | DQN + LLM-encoder 1536-d | −18.02 | 1.028 | discard |

### Run 6 details

- Q-network: 32-d state → 256 → 256 → 15 actions.
- Discount γ=0.99, ε-greedy with linear decay.
- The agent never produces a `mdp_accuracy>0` rollout.
- Cumulative reward curve is flat after episode 8.

### Run 9 details

- Frozen Qwen2.5-Math-1.5B last-hidden-state (1536-d) as the state vector.
- All other hyperparameters identical to R6.
- `avg_reward=-18.02` — richer encoding, same dead reward.

### What RL learned

The reward signal carries no information. Every algorithm converges to `error_loss=1.028`.
The Q-network, the SARSA update, and the PPO policy all learn nothing because the reward
surface is constant under every action.

## The 3-layer cascade (diagnosis)

1. **Layer 1 (MDP design)**: the 15 SymPy operations are equivalence-preserving. They
   expand, simplify, factor — but never change the mathematical value of an expression.
   The start equation and the target are not themselves equivalent; no sequence of
   value-preserving operations can bridge the gap.
2. **Layer 2 (reward signal)**: with `error_loss` invariant under the action set, the
   reward surface is constant, and the only learnable feature is the step penalty. The
   agent learns to minimize steps — i.e. to do nothing.
3. **Layer 3 (curriculum)**: the synthetic dataset teaches derivation using operations
   outside the action vocabulary, so the model has nothing to imitate at the action level.

## The pivot (worklog line 56)

Reading the failure as a research question:

> "Stop trying to make broken systems learn. Ask why they're broken, and prove it."

The loop was reconfigured. New primary metric: `novelty_score` (0–100). The remaining 20
runs (R10–R29) develop the theory chain presented in the paper.

## Honest framing

- 15+ assertion-caught bugs across the 29-run session (worklog lines 22, 33, 67, 96, 126,
  146, 167, 196, 251, 261, 271, 291, etc.).
- The most consequential: the **cache-key bug in run-6** (line 67). The `_constraint_sols`
  memoization was keyed on nothing while `make_instance`'s `sin²+cos²-1` pad is NOT
  auto-simplified by SymPy, so instance truths differed cross-instance and the cache
  returned wrong roots. Caught via a bimodal accuracy-by-instance pattern.
- The SFT/RL phase 1–2 results above are **the** empirical input that made the theory
  necessary. Every equation in the paper is a closed-form answer to "why did these fail?".

## Files

- `experiments/run-1.log` through `run-9.log` — raw stdout/stderr per run.
- `experiments/run-{1..9}_*.py` — the run scripts.
- `outputs/sft_r{8,32}_lora_f0/` — SFT LoRA adapter checkpoints (untracked; `model.safetensors`
  and the LoRA deltas).
- `archive/autoresearch_initial_spec.md` — the original 5-phase plan that drives runs 1–9.
- `presentation_v1.html` — the original 11-slide deck covering only these nine runs.
- `presentation_v2.html` — the second deck, 18 slides, 7 acts, mixing the failure story
  with the theory chain.
- `presentation_v3.html` — the Track-B publication deck, 20 slides, with the "What Failed /
  What I Got" split-screen and the limitations slide.

## Reproducibility

```bash
# from repo root, single seed:
bash reproduce.sh --phase1
# regenerates runs 1–9 and verifies the eval_loss / error_loss numbers
# expected runtime on RTX 3050: ~6 hours
```

See `papers/supplementary/S6_reproducibility.md` for the full recipe.
