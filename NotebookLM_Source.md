# Axiom: Math Autoresearch Project Summary (Deep-Dive Edition)

This document provides an exhaustive technical breakdown of the **Axiom** project and its **Math Autoresearch** initiative. It is designed to provide maximum context for LLM analysis in NotebookLM, covering architecture, optimization, and exact experimental results across 13 algorithm variations.

---

## 1. Project Vision & Philosophy
**Axiom** implements "Autonomous Research" (Autoresearch) where AI agents self-modify and optimize LLM training code.
- **Target Hardware**: Ultra-constrained local devices (RTX 3050 Mobile, 4GB VRAM, 16GB RAM).
- **The Core Loop**: Agents modify `train.py`, execute for exactly 5 minutes (excluding startup), evaluate `val_bpb`, and keep or discard changes.
- **Scaling Law**: Research progresses at ~12 experiments/hour.

---

## 2. Advanced Model Architecture
The project uses a custom GPT implementation optimized for speed and memory on edge devices.

| Feature | Specification |
| :--- | :--- |
| **Layers (Depth)** | 8 - 12 (default 8 for math variants) |
| **Embedding Dim** | 768 (Scaled ∝ Depth * 64) |
| **Attention** | Sliding Window (SSSL pattern: 3 Short, 1 Long) |
| **Positional** | Rotary Embeddings (RoPE) with base 10,000 |
| **Normalization** | RMSNorm (Standard across all blocks) |
| **Logic** | Value Embeddings (ResFormer architecture) with input-dependent gates |
| **Softcapping** | 15.0 (Applied to logits to prevent gradient explosion) |

---

## 3. Optimization & Training Toolchain
A hybrid optimizer approach is used to maximize convergence within the 5-minute window.

### Hybrid Optimizer: Muon-AdamW
- **Muon (Matrix Parameters)**: Orthogonalization-based (Polar Express) for faster feature learning.
- **AdamW (Others)**: Standard for embeddings and scalars.

| Parameter Group | Learning Rate (LR) | Optimizer |
| :--- | :--- | :--- |
| **Matrix Params** | 0.04 (scaled) | Muon |
| **Embeddings** | 0.6 | AdamW |
| **Unembeddings** | 0.004 | AdamW |
| **Scalars** | 0.5 | AdamW |

**Hyperparameters**:
- **Total Batch Size**: 2^19 (~524K tokens)
- **Weight Decay**: 0.2 (cautiously decayed linearly to 0.0)
- **Warmdown Ratio**: 0.5 (aggressive LR reduction for 5-minute convergence)
- **Autocast**: BFloat16 (BF16) enabled for H100/RTX compatibility.

---

## 4. Math Autoresearch Variation Matrix
The project maintains 13 distinct folders representing different algorithm families for mathematical reasoning. Each is evaluated on `gsm8k` and `math500`.

### variation families:
1. **SFT Baselines**:
   - `sft_cot_qwen25`: Standard CoT.
   - `sft_think_qwen25`: Uses `<think>` reasoning tags.
   - `sft_tir_qwen25`: Tool-Integrated Reasoning (Python).
2. **Preference Optimization**:
   - `orpo_qwen25_math`: Direct preference optimization on math traces.
   - `orpo_r1_self_correct`: Training on DeepSeek-R1 style self-correction pairs.
3. **Reinforcement Learning (RL)**:
   - `grpo_lite_rule_reward`: Group Relative Policy Optimization with rule-based rewards for boxed answers.
   - `prm_bootstrap`: Bootstrapping a Process Reward Model.
4. **Search-Based Inference**:
   - `best_of_n_search`: Self-consistency majority voting.
   - `mcts_prm_guided`: Monte Carlo Tree Search guided by the PRM.

---

## 5. Experimental Results (Leaderboard)

Full results from the automated smoke-test pipeline (21 distinct execution phases):

| Variation ID | Phase | Metric | Value | Status |
| :--- | :--- | :--- | :--- | :--- |
| `grpo_lite_rule_reward` | evaluation | **boxed_exact** | **1.0000** | Completed |
| `sft_cot_qwen25` | evaluation | **boxed_exact** | **1.0000** | Completed |
| `orpo_r1_self_correct` | evaluation | **boxed_exact** | **1.0000** | Completed |
| `sft_think_qwen25` | evaluation | **boxed_exact** | **1.0000** | Completed |
| `best_of_n_search` | evaluation | **boxed_exact** | **0.8333** | Completed |
| `mix_tir_orpo_mcts` | evaluation | **boxed_exact** | **0.6250** | Completed |
| `mcts_prm_guided` | evaluation | **boxed_exact** | **0.5000** | Completed |

### Resource Consumption (Efficiency):
- **Peak VRAM**: 1.55 GB to 2.2 GB (Target < 4GB achieved).
- **Latency**: 0.8s to 1.7s per instance.
- **Throughput**: ~512 tokens/sec on target hardware.

---

## 6. Evaluation Logic & Verification
The system uses a non-trivial evaluation stack:
- **`boxed_exact`**: Parses `\boxed{}` content.
- **`symbolic_equivalence`**: Uses **SymPy** for symbolic algebra equivalence check (e.g., `x+1` == `1+x`).
- **`format_adherence`**: Binary check on tag usage (e.g., did it use `<think>`?).
- **`tool_exec_pass_rate`**: For TIR variants, did the generated Python code execute correctly?

---

## 7. Synthetic Data Pipeline
Uses Gemini-1.5-Flash to generate and verify math problems:
- **Judge Scaffold**: Gemini scores step-by-step reasoning for faithfulness.
- **Python Verifier**: Every generated sequence is checked by a local Python interpreter to ensure mathematical ground-truth.
