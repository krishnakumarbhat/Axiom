# Axiom: Local Math Autoresearch & Alignment on Consumer Hardware

Axiom is an experimental framework for testing, fine-tuning, and aligning small language models for mathematical reasoning under severe hardware constraints. It adapts the "autoresearch" paradigm to run resource-efficient pipelines locally on **an RTX 3050 Mobile GPU with 4GB VRAM**.

---

## 1. The Core Problems Solved

1. **The Compute Barrier for Reinforcement Learning & Alignment:**
   * *Problem:* Standard LLM alignment methods like RLHF (using PPO) require multiple active models (Policy, Value/Critic, Reference, and Reward models) loaded in memory simultaneously. This requires enterprise server GPUs (e.g., A100/H100).
   * *Solution:* Axiom implements reference-free alignment (using **ORPO**) and critic-free reinforcement learning (using **GRPO**). By using parameter-efficient fine-tuning (LoRA/Unsloth) and mathematical rule-based rewards, the aim is to fit the pipeline into 4 GB (measured so far: LoRA training of the 1.5B model in 4 bit with 1.6 GB).

2. **The "From-Scratch" Reasoning Bottleneck:**
   * *Problem:* Running short autoresearch loops to train a custom GPT model from scratch on small datasets produces incoherent/gibberish outputs for complex math problems.
   * *Solution:* Axiom shifts focus from training from scratch to fine-tuning specialized, lightweight pre-trained models—specifically **Qwen2.5-Math-1.5B** and **DeepSeek-R1-Distill-Qwen-1.5B**.

3. **Brittle Mathematical Evaluation:**
   * *Problem:* String-matching benchmarks like exact matches reject mathematically equivalent answers (e.g., `x + 1` vs `1 + x` or `\frac{1}{2}` vs `0.5`).
   * *Solution:* Axiom implements a symbolic math evaluation stack using **SymPy**. The pipeline extracts bracketed expressions (`\boxed{}`) and checks symbolic equality ($prediction - gold = 0$), preventing false negatives.

---

## 2. System Architecture & Optimizer Choices

Axiom uses an optimized custom GPT implementation designed for fast inference and convergence on edge devices:
* **Attention Layering:** Alternating sliding window attention pattern (3 short, 1 long attention block) to manage activation memory.
* **Embeddings & Norms:** Rotary Position Embeddings (RoPE) and RMSNorm blocks.
* **Logit Softcapping:** Prevents gradient explosion during aggressive training windows.
* **Hybrid Muon-AdamW Optimizer:**
  * **Muon (Matrix Parameters):** Uses orthogonalization-based optimization (via Polar Express) for faster representation learning.
  * **AdamW (Embeddings/Scalars):** Used for standard embedding weight tables and scaling parameters.

---

## 3. The Variation Matrix

The framework maintains an explicit matrix of **13 distinct algorithm variations** spanning Supervised Fine-Tuning (SFT), preference alignment (ORPO), reinforcement learning (GRPO), and search-based inference:

| Variation ID | Base Model | Core Method / Idea | Key Detail |
| :--- | :--- | :--- | :--- |
| `sft_cot_qwen25` | `Qwen2.5-Math-1.5B` | Standard Chain-of-Thought (CoT) | Baseline fine-tuning |
| `sft_think_qwen25` | `Qwen2.5-Math-1.5B` | Reasoning-tagged CoT | Enforces output inside `<think>` tags |
| `sft_tir_qwen25` | `Qwen2.5-Math-1.5B` | Tool-Integrated Reasoning (TIR) | Emits Python blocks executed locally |
| `sft_r1_distill_bootstrap` | `DeepSeek-R1-Distill-Qwen-1.5B` | Distillation Warm-start | Distilling reasoning patterns |
| `orpo_qwen25_math` | `Qwen2.5-Math-1.5B` | Direct Preference Optimization (ORPO) | Aligns on mathematical chosen/rejected pairs |
| `orpo_r1_self_correct` | `DeepSeek-R1-Distill-Qwen-1.5B` | Self-Correction Alignment | ORPO on self-correction trajectories |
| `grpo_lite_rule_reward` | `Qwen2.5-Math-1.5B` | Group Relative Policy Optimization (GRPO) | Rule-based RL alignment (exact boxed/format rewards) |
| `self_refine_teacher` | `Qwen2.5-Math-1.5B` | Critique-and-Rewrite | Iterative refinement of reasoning steps |
| `prm_bootstrap` | `Qwen2.5-Math-1.5B` | Process Reward Model Bootstrapping | Trains step-level classifiers |
| `best_of_n_search` | `Qwen2.5-Math-1.5B` | Self-Consistency Voting | Majority voting on multiple rollouts |
| `mcts_prm_guided` | `Qwen2.5-Math-1.5B` | Monte Carlo Tree Search | Path search guided by the PRM |
| `mix_sft_orpo` | `Qwen2.5-Math-1.5B` | SFT + ORPO hybrid | SFT warm start followed by ORPO alignment |
| `mix_tir_orpo_mcts` | `Qwen2.5-Math-1.5B` | TIR + ORPO + MCTS | Python tool execution, ORPO tuning, and tree search |

---

## 4. Results

### Measured: the base model
`Qwen/Qwen2.5-Math-1.5B` without any fine-tuning, float16, one Kaggle T4, at most 768 new tokens, scored with this project's scorer. Brackets are 95 % intervals. `scripts/measure.py` repeats it; every answer is in `results/measured/`.

| Test set | Prompt | Method | Questions | Exact match | Mathematically equal | Uses \boxed | Time per question, in batches |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| GSM8K test, first questions | four worked examples | one greedy answer | 400 | 74.2 % [69.7, 78.3] | 74.5 % [70.0, 78.5] | 100 % | 0.57 s |
| GSM8K test, first questions | four worked examples | vote over 8 samples | 200 | 81.5 % [75.5, 86.3] | 81.5 % [75.5, 86.3] | 100 % | 4.49 s |
| GSM8K test, first questions | instruction only | one greedy answer | 400 | 41.0 % [36.3, 45.9] | 42.8 % [38.0, 47.6] | 69 % | 1.59 s |
| GSM8K test, first questions | instruction only | vote over 8 samples | 64 | 68.8 % [56.6, 78.8] | 70.3 % [58.2, 80.1] | 72 % | 12.39 s |
| MATH-500, all questions | four worked examples | one greedy answer | 500 | 45.6 % [41.3, 50.0] | 46.4 % [42.1, 50.8] | 98 % | 2.10 s |
| MATH-500, first questions | four worked examples | vote over 8 samples | 184 | 57.1 % [49.8, 64.0] | 57.6 % [50.4, 64.5] | 99 % | 14.14 s |
| MATH-500, first questions | instruction only | one greedy answer | 500 | 28.4 % [24.6, 32.5] | 30.2 % [26.3, 34.4] | 45 % | 2.01 s |
| MATH-500, first questions | instruction only | vote over 8 samples | 32 | 46.9 % [30.9, 63.6] | 46.9 % [30.9, 63.6] | 55 % | 13.61 s |

- GSM8K test, four worked examples, the same 200 questions: greedy 76.5%, vote 81.5%. Voting repairs 16 answers and breaks 6 (exact sign test p = 0.053).
- MATH-500, four worked examples, the same 184 questions: greedy 50.5%, vote 57.6%. Voting repairs 16 answers and breaks 3 (exact sign test p = 0.0044).
- GSM8K test, instruction only, the same 64 questions: greedy 41%, vote 70%. Voting repairs 19 answers and breaks 0 (exact sign test p = 3.8e-06).
- MATH-500, instruction only, the same 32 questions: greedy 38%, vote 47%. Voting repairs 7 answers and breaks 4 (exact sign test p = 0.55).

Compare a vote only with greedy on the same questions: the vote ran on fewer questions, because it needs 8 answers for each.

The instruction-only prompt was measured first. The base model often repeated the question or did not stop, so many answers have no \boxed result. The prompt with four worked examples was added after that first look. Both are shown.

**Fault in the first run:** the script could stop inside an answer with nested braces, for example after `\boxed{\frac{1}`. It is repaired, and the runs with four worked examples were repeated completely; the greedy scores on the questions of the first run did not change (298 of 400 and 149 of 320). The instruction-only runs were not repeated: there the fault, together with the length limit, cut 4 of the 500 greedy answers on MATH-500, so that value can be up to 0.8 points too low.

### Measured: fine-tuning on the laptop (June 2026)
LoRA rank 8 in 4 bit on 1,071 training examples: evaluation loss 0.76 to 0.20 in 1,871 s, with 1,616 MB of GPU memory. It solved **0 %** of the 15-step derivations, and DQN, SARSA and PPO did not clearly beat a random player. See `experiments/worklog.md`.

### Not measured
The 13 variations are configurations. GRPO, ORPO, the process reward model and the tree search have **no measured accuracy** in this repository. `results/leaderboard.tsv` is a plumbing check with 2 or 3 toy questions per set: the "responses" are written from the answer key, and time and memory come from a formula. Its rows are marked `scaffold_only`. An earlier version of this page showed these values as results. That was wrong.

---

## 5. Getting Started

### Prerequisites
* Linux OS
* Python 3.10+
* [uv](https://docs.astral.sh/uv/) package manager

### Environment Configuration
To run evaluation and avoid package leakage from user directories:
```bash
# Clone the repository
git clone <repo-url>
cd Axiom/axom_wate/autoresearch/math_reasoning

# Sync dependencies
uv sync

# Clean environment execution (to avoid local site-packages pollution)
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -m math_autoresearch.cli smoke
```

### Running Pipelines
* **Validate Configurations:** `uv run python -m math_autoresearch.cli validate`
* **Check Execution Matrix:** `uv run python -m math_autoresearch.cli matrix`
* **Run All Plans:** `uv run python -m math_autoresearch.cli plan --all`
* **Plumbing check, no model:** `uv run python -m math_autoresearch.cli run --all`
* **Real measurement, needs a GPU:** `uv run --extra train python scripts/measure.py gsm8k results/measured 25 examples`
