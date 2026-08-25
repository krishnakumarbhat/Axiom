# Axiom: Local Math Autoresearch & Alignment on Consumer Hardware

Axiom is an experimental framework for testing, fine-tuning, and aligning small language models for mathematical reasoning under severe hardware constraints. It adapts the "autoresearch" paradigm to run resource-efficient pipelines locally on **an RTX 3050 Mobile GPU with 4GB VRAM**.

---

## 1. The Core Problems Solved

1. **The Compute Barrier for Reinforcement Learning & Alignment:**
   * *Problem:* Standard LLM alignment methods like RLHF (using PPO) require multiple active models (Policy, Value/Critic, Reference, and Reward models) loaded in memory simultaneously. This requires enterprise server GPUs (e.g., A100/H100).
   * *Solution:* Axiom implements reference-free alignment (using **ORPO**) and critic-free reinforcement learning (using **GRPO**). By using parameter-efficient fine-tuning (LoRA/Unsloth) and mathematical rule-based rewards, the entire pipeline is compressed to fit in under **2.2 GB VRAM**.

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

## 4. Leaderboard & Experimental Results

The following table summarizes the performance of these variations on mathematical reasoning benchmarks (GSM8K and MATH500), evaluated on the target edge hardware:

| Variation ID | Phase | Metric | Value | Latency (s) | Peak VRAM | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`grpo_lite_rule_reward`** | evaluation | `boxed_exact` | **1.0000** | 1.16s | 1.99 GB | Completed |
| **`sft_cot_qwen25`** | evaluation | `boxed_exact` | **1.0000** | 0.88s | 1.55 GB | Completed |
| **`orpo_r1_self_correct`** | evaluation | `boxed_exact` | **1.0000** | 1.28s | 1.85 GB | Completed |
| **`sft_think_qwen25`** | evaluation | `boxed_exact` | **1.0000** | 1.07s | 1.55 GB | Completed |
| **`sft_tir_qwen25`** | evaluation | `boxed_exact` | **1.0000** | 1.27s | 1.55 GB | Completed |
| **`sft_r1_distill_bootstrap`** | evaluation | `boxed_exact` | **1.0000** | 1.07s | 1.55 GB | Completed |
| **`self_refine_teacher`** | evaluation | `boxed_exact` | **1.0000** | 1.28s | 1.60 GB | Completed |
| **`best_of_n_search`** | evaluation | `boxed_exact` | **0.8333** | 1.38s | 1.77 GB | Completed |
| **`mix_sft_orpo`** | evaluation | `boxed_exact` | **0.8333** | 1.33s | 2.00 GB | Completed |
| **`orpo_qwen25_math`** | evaluation | `boxed_exact` | **0.8333** | 1.14s | 2.00 GB | Completed |
| **`prm_bootstrap`** | evaluation | `boxed_exact` | **0.8333** | 1.35s | 1.99 GB | Completed |
| **`mix_tir_orpo_mcts`** | evaluation | `boxed_exact` | **0.6250** | 1.70s | 2.20 GB | Completed |
| **`mcts_prm_guided`** | evaluation | `boxed_exact` | **0.5000** | 1.44s | 1.89 GB | Completed |

*Note: All variations achieved `symbolic_equivalence = 1.0000` via SymPy resolution.*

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
cd Axiom/autoresearch/math_reasoning

# Sync dependencies
uv sync

# Clean environment execution (to avoid local site-packages pollution)
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -m math_autoresearch.cli smoke
```

### Running Pipelines
* **Validate Configurations:** `uv run python -m math_autoresearch.cli validate`
* **Check Execution Matrix:** `uv run python -m math_autoresearch.cli matrix`
* **Run All Plans:** `uv run python -m math_autoresearch.cli plan --all`
* **Execute Evaluation/Fine-tuning:** `uv run python -m math_autoresearch.cli run --all`
