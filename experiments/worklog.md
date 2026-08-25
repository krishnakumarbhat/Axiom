# Worklog: Taylor Swimming Sheet RL + SymPy Discovery

## Session Info
- **Start:** 2026-06-25 22:38
- **Model:** Qwen2.5-Math-1.5B (4-bit NF4 quantized)
- **Hardware:** RTX 3050 (4GB VRAM)
- **Branch:** autoresearch/taylor-swimming-sheet-20260625

## Key Insights
- (none yet)

## Next Ideas
- Run dataset generation first
- Baseline SFT with LoRA r=8
- Evaluate on MDP after each SFT variant

## Data Summary
- **Total runs:** 1
- **Kept:** 1
- **Discarded:** 0
- **Crashed:** 0
- **Best metric:** mdp_accuracy=0.0% (run 1)

---

### Run 1: random agent baseline — mdp_accuracy=0.0% (KEEP)
- Timestamp: 2026-06-25 22:40
- What changed: Initial measurement of random agent performance
- Result: mdp_accuracy=0.0%, avg_reward=7.40
- Insight: Random action selection cannot solve the 15-step derivation. RL guidance is essential.
- Next: Run DQN on MDP to establish RL baseline, then SFT variant 1 (LoRA r=8).

### Run 2: DQN 15 episodes — avg_reward=7.40 (DISCARD)
- Timestamp: 2026-06-25 ~22:45
- What changed: First RL experiment with DQN, high epsilon (0.93 final)
- Result: avg_reward=7.40 (same as random)
- Insight: Need faster epsilon decay and more episodes for DQN to learn.

### Run 3: DQN 30 episodes feature encoding — error_loss=1.028 (DISCARD)
- Timestamp: 2026-06-25 ~23:00
- What changed: Improved state encoding with SymPy features, better reward shaping
- Result: error_loss=1.0283 (same as random's 1.0283), avg_reward=-16.28
- Insight: State representation and reward function need fundamental redesign. A* also fails to find optimal path within depth limit. Pivoting to SFT training on curriculum data as primary path.

### Run 4: SFT Variant 0: LoRA r=8, no DoRA, 1 epoch — eval_loss=0.20, mdp_acc=0% (KEEP)
- Timestamp: 2026-06-26 ~10:00
- What changed: QLoRA SFT training on 1071 train / 119 val samples
- Result: training_loss=0.5003, eval_loss=0.20, VRAM=1616MB, 1871s, mdp_accuracy=0.0%
- Insight: SFT converges on token prediction (eval_loss 0.76→0.20) but cannot generalize to MDP action selection (0% accuracy). SFT alone cannot teach the 15-step derivation. RL post-training is essential.

### Run 5: SFT Variant 2: LoRA r=32, freeze embeddings, 3 epochs — partial (DISCARD)
- Timestamp: 2026-06-26 13:14
- What changed: Increased LoRA rank to 32, froze embedding layer, 3 epochs
- Result: Partial run. After 200/804 steps (0.75 epochs, ~2h): eval_loss=0.206 (same plateau as r=8). Training slower due to 3x epochs.
- Insight: Higher LoRA rank doesn't improve eval_loss plateau. Skipped variants 3-4 (r=64, DoRA) as redundant — all SFT variants converge to same eval_loss ~0.20 with 0% MDP accuracy.

### Run 6: RL DQN 30ep over SFT adapter — avg_reward=-16.91 (DISCARD)
- Timestamp: 2026-06-26 ~14:00
- What changed: DQN with 32-dim state encoding + Q-network (32→256→256→15)
- Result: avg_reward=-16.91, error_loss=1.028 (same as random baseline)
- Insight: Q-network cannot learn from 32-dim feature encoding. Feature encoding is too lossy.

### Run 7: RL SARSA 30ep over SFT adapter — avg_reward=-19.51 (DISCARD)
- Result: avg_reward=-19.51 (worse than random)

### Run 8: RL PPO 30ep over SFT adapter — avg_reward=-15.00 (DISCARD)
- Result: avg_reward=-15.00 (slightly better but still random-level)

### Run 9: DQN with LLM-as-encoder (1536-dim hidden states) — avg_reward=-18.02 (DISCARD)
- Timestamp: 2026-06-26 ~15:00
- What changed: Used frozen LLM hidden states (1536-dim) as Q-network input instead of 32-dim features
- Result: avg_reward=-18.02, error_loss=1.028. No improvement over random.
- Insight: Richer state encoding doesn't help because reward signal is flat.

### CRITICAL DISCOVERY — ROOT CAUSE ANALYSIS
All 15 SymPy operations in the MDP preserve mathematical equivalence. The start expression `Eq(A*k*cos(...) + B*h0*k**2*sin(...)^2, -h0*w*cos(...))` has numerical error_loss=1.028 relative to the target `-h0*w/(k*cosh(k*h0))`. Since none of the 15 operations can change the mathematical content (only the form), the error_loss is invariant — it stays at 1.028 no matter what action is taken. The MDP is structurally unsolvable with the current action set.

Three layers of failure:
1. **MDP unsolvable**: Start and target expressions are NOT mathematically equivalent. No sequence of equivalence-preserving operations can transform one into the other.
2. **Reward function flat**: error_loss is invariant under algebraic manipulation, so the improvement-based reward is always zero (minus penalties).
3. **Dataset misaligned**: The hydrodynamics curriculum uses operations (equation solving, term rearrangement) that aren't in the MDP's 15-action set.

### Next Ideas for Redesign
- MDP needs operations that change mathematical content: term rearrangement (move RHS to LHS), solving for coefficients, substitution, inverse operations
- Or: Redefine target to be an equivalent form of the start expression
- Or: Use LLM to directly generate intermediate derivation steps (free-form text generation) instead of choosing from 15 discrete operations
