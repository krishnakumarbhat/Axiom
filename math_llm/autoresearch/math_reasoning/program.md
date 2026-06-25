# Math Autoresearch Program

This program adapts the original `autoresearch/program.md` idea to edge-hardware mathematical reasoning.

## Scope

Only work inside `math_reasoning/`.

Read these files before changing anything substantial:

1. `README.md`
2. `src/math_autoresearch/catalog.py`
3. `src/math_autoresearch/config.py`
4. `src/math_autoresearch/planner.py`
5. The target variation folder in `variations/<name>/experiment.json`

## Core Rules

1. Keep each algorithm variation in its own folder.
2. Do not collapse the matrix into one monolithic config.
3. Keep the evaluation stack shared unless there is a very strong reason to revise it.
4. Prefer changes that improve reasoning quality without breaking the edge-hardware budget.
5. Record outcomes in `results/leaderboard.tsv` using one row per run.

## Experiment Loop

Before a live run:

1. Validate the whole matrix.
2. Generate a plan for the specific variation.
3. Check whether the phase is `implemented` or `blueprint`.
4. If it is `implemented`, use the plan as the source of truth for the run.
5. If it is `blueprint`, improve the scaffold or choose a different implemented variation.

Useful commands:

```bash
uv run python -m math_autoresearch.cli validate
uv run python -m math_autoresearch.cli matrix
uv run python -m math_autoresearch.cli plan --variation sft_think_qwen25
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -m math_autoresearch.cli smoke
```

## What To Optimize

Primary objective:

- Improve mathematical reasoning accuracy on `gsm8k_test`, `math500`, and the AIME slices without exceeding the memory envelope.

Secondary objectives:

- Preserve boxed-answer formatting.
- Preserve `<think>` fidelity when required.
- Keep dataset footprint below 1GB unless the variation explicitly justifies a streamed subset.
- Prefer simpler variations when results are tied.

## Good Mutations

- Change dataset mixes.
- Change prompt templates.
- Change LoRA rank, learning rate, sequence length, and accumulation within the hardware profile.
- Add or remove an ORPO phase.
- Swap between greedy, best-of-N, critique-rewrite, and MCTS-style inference for the same trained checkpoint.
- Create hybrid variants when two nearby ideas look complementary.

## Bad Mutations

- Breaking the shared metric extraction.
- Hiding variation logic in ad hoc code instead of config.
- Growing sequence length or batch size beyond the edge profile without explicitly marking the config as incompatible.
- Treating exact-string match as the only evaluation signal.

## Logging Format

`results/leaderboard.tsv` columns:

```text
variation	phase	metric	value	status	notes
```

Example:

```text
variation	phase	metric	value	status	notes
sft_think_qwen25	bootstrap_sft	gsm8k_boxed_exact	0.7140	keep	verified gemini traces improved formatting stability
```

Keep the notes short and factual.