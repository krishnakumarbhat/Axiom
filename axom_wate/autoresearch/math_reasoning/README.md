# Math Autoresearch

This nested project adapts the Karpathy-style autoresearch workflow to small-model mathematical reasoning under the hardware constraints described in the brief: Linux, RTX 3050 mobile with 4GB VRAM, i5-class CPU, and limited local RAM.

The goal is not to brute-force one training recipe. The goal is to maintain an explicit experiment matrix with separate folders per algorithm family, shared evaluation, and a synthetic-data path that can be improved by an autonomous agent over time.

## What Is Included

- A separate folder for each algorithm variation in `variations/`.
- A shared config loader and planner that validates every variation against the edge-hardware budget.
- A math evaluation module that scores exact answers, boxed answers, symbolic equivalence, and format adherence.
- A Gemini-based judge scaffold for ambiguous cases.
- A Gemini synthetic-data scaffold with local Python verification hooks.
- A plumbing check in `results/leaderboard.tsv` (status `scaffold_only`: answers come from the answer key, not from a model).
- A real measurement of the base model: `scripts/measure.py`, results in `results/measured/`.
- A new `program.md` tuned for this math-specific autoresearch loop.

## Variation Matrix

The current matrix mixes supervised fine-tuning, ORPO alignment, self-refinement, lightweight GRPO, PRM bootstrapping, and inference-time search.

| Folder | Base model | Main idea |
| --- | --- | --- |
| `sft_cot_qwen25` | `Qwen/Qwen2.5-Math-1.5B` | Plain CoT SFT baseline |
| `sft_think_qwen25` | `Qwen/Qwen2.5-Math-1.5B` | `<think>`-formatted SFT |
| `sft_tir_qwen25` | `Qwen/Qwen2.5-Math-1.5B` | Tool-integrated reasoning SFT |
| `sft_r1_distill_bootstrap` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | Distilled reasoning bootstrap |
| `orpo_qwen25_math` | `Qwen/Qwen2.5-Math-1.5B` | ORPO on chosen/rejected traces |
| `orpo_r1_self_correct` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | ORPO on self-correction pairs |
| `grpo_lite_rule_reward` | `Qwen/Qwen2.5-Math-1.5B` | Lightweight rule-based GRPO plan |
| `self_refine_teacher` | `Qwen/Qwen2.5-Math-1.5B` | Critique-and-rewrite traces |
| `prm_bootstrap` | `Qwen/Qwen2.5-Math-1.5B` | Process reward bootstrap plan |
| `best_of_n_search` | `Qwen/Qwen2.5-Math-1.5B` | Inference-only best-of-N / self-consistency |
| `mcts_prm_guided` | `Qwen/Qwen2.5-Math-1.5B` | PRM-guided MCTS plan |
| `mix_sft_orpo` | `Qwen/Qwen2.5-Math-1.5B` | SFT warm start followed by ORPO |
| `mix_tir_orpo_mcts` | `Qwen/Qwen2.5-Math-1.5B` | TIR SFT + ORPO + MCTS hybrid |

## Evaluation Strategy

Every variation is evaluated against the same benchmark interface and metric stack.

Primary benchmarks:

- `gsm8k_test` for stable arithmetic reasoning.
- `math500` for harder symbolic reasoning.
- `aime24` and `aime25_mini` for search-heavy inference variants.

Primary metrics:

- `boxed_exact`: exact match on extracted `\boxed{}` answer.
- `symbolic_equivalence`: symbolic equivalence using `sympy` and LaTeX parsing when possible.
- `format_adherence`: whether the response followed `<think>` / tool / boxed constraints.
- `tool_exec_pass_rate`: only for TIR-style runs. At the moment it only counts answers that contain Python code; nothing is executed.
- `latency_seconds` and `peak_vram_gb`: inference cost on constrained hardware.
- `gemini_judge_score`: optional LLM-as-a-judge score for ambiguous outputs or faithfulness checks.

This combination avoids over-trusting raw exact string match while still keeping a deterministic primary metric.

## Quick Start

From this directory:

```bash
uv sync
uv run python -m math_autoresearch.cli validate
uv run python -m math_autoresearch.cli matrix
uv run python -m math_autoresearch.cli plan --all
uv run python -m math_autoresearch.cli run --all
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -m math_autoresearch.cli smoke
```

If you want Gemini judging or data synthesis support:

```bash
uv sync --extra judge
export GEMINI_API_KEY=...
```

If you want to install the live fine-tuning stack later:

```bash
uv sync --extra train
```

Unsloth is intentionally kept as a manual install because it is hardware- and CUDA-sensitive. The planner warns when a variation expects an Unsloth backend.

## Smoke Testing

The project includes a built-in smoke runner that exercises every variation through its current executable path and writes per-run logs to `results/smoke/`.

Recommended command:

```bash
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -m math_autoresearch.cli smoke
```

Why the explicit environment cleanup is needed: this machine leaks user-site Python packages from `/home/pope/.local/lib/python3.10/site-packages`, which can break imports inside the nested Python 3.13 venv. Unsetting `PYTHONPATH` and `PYTHONHOME` and forcing `PYTHONNOUSERSITE=1` keeps the nested environment isolated.

## Project Layout

```text
math_reasoning/
  README.md
  program.md
  pyproject.toml
  results/
    leaderboard.tsv
  scripts/
    run_matrix.py
  src/math_autoresearch/
    catalog.py
    config.py
    evaluation.py
    judge.py
    planner.py
    search.py
    synthesize.py
    train.py
    cli.py
  variations/
    <one folder per variation>/
      experiment.json
```

## Notes

- The shared planner and validator are implemented now and are runnable.
- The local executor now runs every variation end to end through scaffold artifacts, benchmark predictions, and leaderboard publishing without requiring heavyweight model downloads.
- The live TRL or Unsloth backends are still optional if you want to replace the scaffold executor with actual fine-tuning on this hardware.
- The variation configs are explicit so an autonomous agent can compare, prune, combine, or mutate them without inventing hidden state.