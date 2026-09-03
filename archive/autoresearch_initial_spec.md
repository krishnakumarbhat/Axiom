# Autoresearch: Taylor Swimming Sheet RL + SymPy Discovery

## Objective
Automate discovery of G.I. Taylor's swimming sheet closed-form equations using RL + SymPy. Train a Qwen2.5-Math-1.5B model (4-bit quantized, PEFT/LoRA) inside a custom Python MDP where the state is a mathematical expression and actions are 15 discrete SymPy operations. The environment verifies every transition with SymPy. Track % successful 15-step derivations and derivation error loss.

## Metrics
- **Primary**: derivation_accuracy (% of successful 15-step derivations, higher is better)
- **Secondary**: derivation_error_loss, vram_usage_mb, tokens_per_second

## How to Run
`./autoresearch.sh` — outputs `METRIC name=number` lines.

## Files in Scope
- `src/sympy_mdp_env.py` — SymPy MDP with 15 discrete operations for the Taylor swimming sheet derivation
- `src/training_pipeline.py` — QLoRA + PEFT training pipeline with 4-bit quantization
- `src/dataset_gen.py` — Synthetic dataset generation (NuminaMath-CoT subset + hydrodynamics curriculum)
- `src/rl_algorithms.py` — RL algorithm implementations (gRPO, DQN, SARSA, MCTS, PPO, SAC)
- `src/experiment_runner.py` — Orchestrator for experiment sweep matrix
- `autoresearch.sh` — Entry point benchmark runner
- `autoresearch.jsonl` — Experiment state
- `experiments/worklog.md` — Narrative log
- `model.safetensors` — Qwen2.5-Math-1.5B weights (untracked)

## Off Limits
- Do not modify `model.safetensors` directly (only via training pipeline)

## Constraints
- 4GB VRAM hard limit (RTX 3050): use bitsandbytes 4-bit NF4 quantization, LoRA rank <= 64
- Max 8-hour experiment window
- Every state transition must be SymPy-verified deterministically
- Gradient descent monitoring: stop early on plateaus, pivot to next config

## What's Been Tried
- (Initial setup — no experiments yet)

## Experiment Plan

### Phase 1: SFT/Transfer Learning (5 variations)
1. Baseline: LoRA r=8, no DoRA, full model
2. LoRA r=16, DoRA enabled
3. LoRA r=32, no DoRA, freeze embeddings
4. LoRA r=64, DoRA enabled, freeze first 8 layers
5. LoRA r=8+adaptive, DoRA, freeze embeddings + first 4 layers

### Phase 2: RL over best SFT model (10 algorithms)
1. gRPO (group-relative policy optimization)
2. Deep Q-Learning (DQN)
3. SARSA
4. MCTS (Monte Carlo Tree Search)
5. PPO
6. SAC (Soft Actor-Critic)
7. REINFORCE
8. A2C (Advantage Actor-Critic)
9. TD3 (Twin Delayed DDPG)
10. CEM (Cross-Entropy Method)
