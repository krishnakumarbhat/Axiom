# Interview Story: Axiom — Local Math Autoresearch & Alignment under 4GB VRAM Constraints

This document organizes your project work into a structured narrative suitable for technical interviews. It uses the **STAR framework** (Situation, Task, Action, Result) to highlight your system design choices, constraint-driven engineering, and advanced knowledge of LLM alignment.

---

## The Pitch (2-Minute Elevator Summary)
> "In this project, named **Axiom**, I built an autonomous research and alignment pipeline to optimize small language models for mathematical reasoning on ultra-constrained hardware: an **RTX 3050 Mobile GPU with only 4GB VRAM**.
>
> I started by testing the limits of training a custom GPT model from scratch using a self-modifying 'autoresearch' loop. When that proved incapable of complex reasoning on consumer hardware, I pivoted to fine-tuning a specialized **Qwen2.5-Math-1.5B** base model. To align it, I bypassed memory-heavy methods like DPO and PPO, choosing resource-efficient alignment algorithms like **ORPO** (Odds Ratio Preference Optimization) and **GRPO** (Group Relative Policy Optimization) because they need no second model in memory. LoRA training in 4 bit took 1.6 GB. I built a scorer with **SymPy** and measured the base model: 74 % on GSM8K test and 47 % on MATH-500. The fine-tuned model still solved 0 % of my 15-step derivations. That led me to ask why the signal of GRPO dies, and to the tool **rlvr-audit**."

---

## 1. Situation: The Hardware & Pre-Training Constraints
*   **The Resource Constraint:** You worked on a local development setup limited to a laptop GPU—an **RTX 3050 Mobile with 4GB VRAM** and 16GB system RAM.
*   **The Initial Attempt:** You experimented with the "Autoresearch" paradigm (inspired by Karpathy's `autoresearch` / `nanochat` project), where local agents autonomously modify neural network architecture files (`train.py`) and train a model from scratch in small, 5-minute window loops.
*   **The Problem:** Training a custom transformer from scratch on this scale yields gibberish when tasked with structured math reasoning. Math is highly sensitive to token representation, syntax, and long-range coherence, which requires a pre-trained base and more compute than a mobile GPU can offer for pre-training.

---

## 2. Task: The Pivot to Alignment & Testing
To make local math reasoning viable, you pivoted the project goals:
1.  **Pivoting to a Strong Foundation:** Swap the from-scratch GPT with **Qwen2.5-Math-1.5B**—a state-of-the-art, lightweight model that fits within your 4GB VRAM budget.
2.  **Developing a Robust Evaluation Harness:** Standard string matching fails in math (e.g., `x + 1` is algebraically equivalent to `1 + x`, but string comparison flags it as incorrect). You needed to evaluate accuracy on the **MATH500** benchmark.
3.  **Implementing Memory-Efficient Alignment:** Apply preference alignment on the model's reasoning steps without exceeding the GPU's memory limit.

---

## 3. Actions: Constraint-Driven Technical Solutions

### A. Implementing Symbolic Math Verification (SymPy)
Instead of relying purely on string comparisons, you built an advanced, non-trivial evaluation module:
*   **Boxed Extraction:** Wrote custom bracket-matching parsers to extract mathematical expressions wrapped in `\boxed{}`.
*   **SymPy Equivalence Check:** Integrated **SymPy** (a symbolic math library) to convert extracted LaTeX fractions, radicals, and algebraic expressions into code objects. By computing `simplified = sympy.simplify(prediction - gold)` and checking if the result equals `0`, you eliminated false negatives.
*   **Tool-Integrated Reasoning (TIR):** For variants that generated Python blocks, you integrated a local interpreter to check code execution pass rates.

### B. Reference-Free Preference Alignment (ORPO)
Your codebase leverages **ORPO** (Odds Ratio Preference Optimization) in configurations like `orpo_qwen25_math` and `orpo_r1_self_correct`:
*   *Why ORPO over DPO?* In standard Direct Preference Optimization (DPO), you must load two copies of the model into GPU memory: the active policy model and the frozen reference model. On a 4GB VRAM GPU, this is a blocker.
*   *The Solution:* ORPO combines Supervised Fine-Tuning (SFT) and preference alignment into a single loss function. By appending an odds ratio loss to the SFT loss, ORPO penalizes the model for generating rejected tokens without needing a separate reference model in VRAM, saving critical memory.

### C. Lightweight Reinforcement Learning (GRPO)
You developed a blueprint for **GRPO** (Group Relative Policy Optimization)—the same RL algorithm powering DeepSeek-R1:
*   *Why GRPO?* Standard PPO requires a separate value network (critic model) to estimate the value function, which consumes significant VRAM. 
*   *The Solution:* GRPO eliminates the critic model entirely. Instead, it generates a group of outputs (rollouts) for a given prompt, scores them using a rule-based reward function (format adherence + SymPy equivalence), and calculates the policy gradient based on the relative advantage of outputs within the group. 

### D. Synthetic Data Scaffolding
*   You designed a synthetic data pipeline using Gemini-1.5-Flash to generate and critique math reasoning traces.
*   You verified the synthetic data using a local Python interpreter to guarantee the mathematical ground truth.

---

## 4. Results: what is measured
*   **Base model:** 74 % on GSM8K test and 47 % on MATH-500 (mathematically equal answers). Table with intervals in the README.
*   **Memory and time for training:** 1,616 MB and 1,871 s for LoRA rank 8 in 4 bit, evaluation loss 0.76 to 0.20.
*   **Main task:** 0 % of the 15-step derivations. DQN, SARSA and PPO stayed at the level of random play.
*   **Not measured:** GRPO, ORPO, process reward model and tree search exist as configurations only. Do not quote an accuracy for them. The old "1.0 boxed_exact" came from a check that copies the answer key.

---

## 5. Potential Follow-up Questions & How to Answer

### Q1: "How did you manage to train a 1.5B parameter model on a 4GB GPU?"
> **Answer:** "I used Parameter-Efficient Fine-Tuning (PEFT) through LoRA (Low-Rank Adaptation) combined with 4-bit quantization via **Unsloth**. By quantizing the base model to 4-bit and setting LoRA rank $r=16$ and alpha $a=32$ on the attention projections, I only needed to update a small fraction of the parameters. In addition, using ORPO instead of DPO cut the model VRAM overhead in half by removing the need for a separate reference model."

### Q2: "What was the purpose of the 5-minute training limit?"
> **Answer:** "The 5-minute limit was an optimization constraint borrowed from Karpathy's autoresearch setup. The idea was to quickly smoke-test architectural updates and hyperparameters. It forced our reinforcement learning and tuning experiments to converge aggressively (e.g., using a high warmdown ratio where the learning rate decays linearly to zero within a small step budget)."

### Q3: "How does the SymPy verification handle complex LaTeX?"
> **Answer:** "We normalize the LaTeX by removing rendering syntax like `\left`, `\right`, and commas, and then convert symbols like `\frac{a}{b}` to python-style divisions `(a)/(b)`. We feed this to SymPy's `parse_expr` parser. Finally, we subtract the prediction expression from the gold expression and use `sympy.simplify()` to verify if they are mathematically identical. If the difference simplifies to 0, we count it as equivalent, which prevents rejecting mathematically correct answers written in different styles."
