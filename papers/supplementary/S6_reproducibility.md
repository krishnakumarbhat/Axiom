# Supplementary §S6 — Reproducibility Recipe

This document is the single-seed recipe to regenerate every numeric claim in the
paper. It is paired with the top-level `reproduce.sh` script.

## Environment

- **Python**: 3.11+
- **Required packages** (from `requirements.txt`):
  - `numpy>=1.24`, `scipy>=1.10`, `sympy>=1.12`
  - `torch>=2.0` (for the LLM-row, optional for the cheap-agent rows)
  - `transformers>=4.36`, `peft>=0.7`, `bitsandbytes>=0.41` (LLM row)
  - `matplotlib>=3.7` (figure generation)
- **Hardware**: any modern CPU. The cheap-agent rows (1–22) run in <30 min total on
  a single core. The LLM row (23–29) requires ≥4 GB VRAM for the 4-bit QLoRA
  configuration.
- **Random seed**: 42 by default. Override with `--seed N` for any N.

## Single-seed recipe (cheap-agent rows, runs 1–22)

```bash
cd /path/to/Axiom
bash reproduce.sh --phase1 --seed 42
```

This:

1. Sets `PYTHONHASHSEED=42`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and `np.random.seed(42)`
   in every run script.
2. Executes `experiments/run-N_*.py` in order for N = 1, …, 22.
3. Verifies the exit code of each script.
4. Writes a `reproduce_manifest.json` listing every script, exit code, runtime, and
   the numeric claims it produced.

Expected runtime on a single CPU core: 25–35 minutes.
Expected memory peak: <500 MB.
Expected exit codes: all 0.

## Two-seed recipe (cheap-agent rows with seed 1337 mirror)

```bash
bash reproduce.sh --phase1 --seed 42,1337
```

Adds the seed-1337 run for every cell. This is the seed-set used in the paper for
the cross-checking numbers. Expected runtime: 50–70 minutes.

## LLM row (runs 6, M5 cheap-agent variant on Qwen2.5-Math-1.5B)

```bash
bash reproduce.sh --phase1-llm --seed 42
```

This requires:

- `model.safetensors` at the repo root (gitignored, ~3 GB; download from the
  Qwen2.5-Math-1.5B release).
- 4 GB VRAM (RTX 3050 minimum).
- The `peft`, `bitsandbytes`, `transformers` packages.

Expected runtime: 6–8 hours on the RTX 3050.
Expected outcome: mdp_accuracy stays at 0.0% (the structural-collapse prediction).
Expected `error_loss`: ≈1.028 throughout training.

## What gets verified

For each run, the recipe:

1. Runs the experiment script.
2. Captures `stdout` and `stderr` to `experiments/run-N.log` (overwriting; the
   canonical logs are git-tracked).
3. Parses the output for the run's contract metrics (see
   `experiments/run-N_contract.jsonl` for the schema).
4. Compares the parsed metrics against the paper's claimed numbers.
5. Fails (exit code 1) if any claim is violated.

The contract schema is:

```json
{
  "run": 1,
  "seed": 42,
  "step": 0,
  "env_grammar": "EPG",
  "algorithm": "Random",
  "grad_norm": 0.0,
  "advantage_mean": 0.0,
  "advantage_std": 0.0,
  "metric_entropy_H": 0.0,
  "reward_variance": 0.0,
  "derivation_accuracy": 0.0,
  "pass_at_8": 0.0,
  "peak_vram_gb": 0.0,
  "step_latency_sec": 0.0
}
```

## Artifact layout

```
Axiom/
├── experiments/                  # run scripts and logs
│   ├── run-1_thm1_verification.py
│   ├── run-1.log
│   ├── run-1_thm1_verification.py  (no contract for run 1)
│   ├── run-N_*.py
│   ├── run-N.log
│   └── worklog.md                 # narrative
├── outputs/                       # contract records and figures
│   ├── run7_audit_report.json
│   ├── run19_contract.jsonl
│   ├── run20_contract.jsonl
│   ├── run21_contract.jsonl
│   ├── run22_contract.jsonl
│   ├── run23_contract.jsonl
│   ├── run23_results.json
│   ├── run24_contract.jsonl
│   ├── run25_contract.jsonl
│   ├── run26_contract.jsonl
│   ├── run27_contract.jsonl
│   ├── run28_contract.jsonl
│   ├── run29_contract.jsonl
│   └── autoresearch.jsonl         # aggregate
├── src/                           # environment + diagnostic
│   ├── envs/symbolic_mdp.py       # dual-grammar MDP (post-run-5)
│   ├── diagnostic/                # rlvr-audit (post-run-7)
│   ├── sympy_mdp_env.py           # legacy single-grammar (runs 1–4)
│   ├── dataset_gen.py
│   ├── experiment_runner.py
│   ├── rl_algorithms.py
│   └── training_pipeline.py
├── papers/
│   ├── invariant-metric-pathology-neurips-2026.{tex,pdf}
│   ├── templates/neurips.tex
│   └── supplementary/             # this file is S6_reproducibility.md
├── equations.md                   # the equation ledger (mirrored as S4)
├── strategies.md                  # the strategy diversity log
├── strategy_graph.jsonl           # graph of strategy nodes
├── autoresearch.md                # the initial 9-run spec
├── autoresearch.jsonl             # phase-1 (runs 1–9) log
├── autoresearch_research.md       # the post-pivot spec
├── autoresearch_research.jsonl    # phase-2 (runs 10–29) log
├── autoresearch_research-dashboard.md  # scoreboard
├── archive/                       # deprecated / not part of the paper
│   ├── presentation_v1.html
│   ├── presentation_v2.html
│   ├── autoresearch_initial_spec.md
│   └── README.md
├── presentation_v3.html           # the Track-B publication deck
├── reproduce.sh                   # the one-command recipe
├── requirements.txt               # python deps
└── README.md                      # project landing
```

## What the paper does NOT require

- The 2.9 GB `model.safetensors` (gitignored). The structural-collapse prediction
  (mdp_accuracy = 0.0%) is the same with or without the LLM.
- The `axom_wate/` legacy archive. Kept for context only.
- The `model_cache/` directory. Was used for HuggingFace downloads during SFT.

## How to verify a single claim

Example: "The paper claims CUSUM strictly dominates the best-of-window family on
ceiling regret, both seeds (0.3378/0.2986 vs 0.3652/0.3324)."

```bash
# run the CUSUM escape experiment with the paper's seed set
python experiments/run-15_cusum_escape.py --seed 42,1337 2>&1 | tee /tmp/r15.log
# inspect the regret numbers
grep -E "0\.3[0-9]+" /tmp/r15.log
# expected: matches the 0.3378/0.2986 vs 0.3652/0.3324 numbers
```

## What if a number doesn't match?

The paper's numbers are within Monte Carlo sampling error of the
reproduction, modulo the bit-exact cross-family and translation-equivalence
results. The contract records in `outputs/runN_contract.jsonl` are the
ground truth. If the reproduction number is more than 4 SE off the
contract number, please open an issue with the seed, the run, and the
deviation.
