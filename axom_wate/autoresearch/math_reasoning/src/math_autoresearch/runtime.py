"""Plumbing check for the experiment matrix.

No model runs in this file. The "responses" are written from the answer key, so that
configs, scorer and file formats can be tested in seconds. scripts/measure.py asks a
real model.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .catalog import PROMPT_TEMPLATES
from .config import ExperimentConfig, PhaseConfig
from .evaluation import aggregate_scores, extract_answer, score_response
from .planner import build_plan


# Status of every row that this file writes.
SCAFFOLD_STATUS = "scaffold_only"

THINK_TEMPLATES = {"math_think_boxed", "teacher_distillation", "self_refine"}

BENCHMARK_CASES: dict[str, list[dict[str, str]]] = {
    "gsm8k_test": [
        {
            "id": "gsm8k_1",
            "question": "A student solves 2 problems on Monday and 3 more on Tuesday. How many problems total?",
            "gold_answer": r"\boxed{5}",
        },
        {
            "id": "gsm8k_2",
            "question": "A train has 12 cars and 4 are removed. How many remain?",
            "gold_answer": r"\boxed{8}",
        },
    ],
    "math500": [
        {
            "id": "math500_1",
            "question": "Simplify one half as an exact rational number.",
            "gold_answer": r"\boxed{1/2}",
        },
        {
            "id": "math500_2",
            "question": "Evaluate the principal square root of 4.",
            "gold_answer": r"\boxed{2}",
        },
    ],
    "aime24": [
        {
            "id": "aime24_1",
            "question": "Compute the remainder when 17 is divided by 5.",
            "gold_answer": r"\boxed{2}",
        },
        {
            "id": "aime24_2",
            "question": "What is 3 factorial?",
            "gold_answer": r"\boxed{6}",
        },
    ],
    "aime25_mini": [
        {
            "id": "aime25mini_1",
            "question": "A sequence starts 1, 4, 9. What is the next square number?",
            "gold_answer": r"\boxed{16}",
        },
        {
            "id": "aime25mini_2",
            "question": "If x = 7, what is x + 5?",
            "gold_answer": r"\boxed{12}",
        },
    ],
}


@dataclass(frozen=True)
class PhaseExecutionResult:
    name: str
    objective: str
    runtime: str
    status: str
    output_dir: str
    dataset_manifest: str
    preview_dataset: str
    model_artifact: str
    metrics: dict[str, Any]
    notes: str


@dataclass(frozen=True)
class BenchmarkExecutionResult:
    name: str
    sample_count: int
    predictions_path: str
    metrics_path: str
    metrics: dict[str, float]


@dataclass(frozen=True)
class ExperimentExecutionResult:
    variation: str
    output_dir: str
    plan_path: str
    phase_results: list[PhaseExecutionResult]
    evaluation_results: list[BenchmarkExecutionResult]
    aggregate_metrics: dict[str, float]
    leaderboard_path: str
    status: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "variation": self.variation,
            "output_dir": self.output_dir,
            "plan_path": self.plan_path,
            "phase_results": [asdict(result) for result in self.phase_results],
            "evaluation_results": [asdict(result) for result in self.evaluation_results],
            "aggregate_metrics": self.aggregate_metrics,
            "leaderboard_path": self.leaderboard_path,
            "status": self.status,
            "notes": self.notes,
        }


def _project_root(experiment: ExperimentConfig) -> Path:
    return experiment.config_path.parents[2]


def _results_root(experiment: ExperimentConfig, output_root: str | Path | None = None) -> Path:
    if output_root is not None:
        return Path(output_root)
    return _project_root(experiment) / "results" / "runs"


def _leaderboard_path(experiment: ExperimentConfig, output_root: str | Path | None = None) -> Path:
    if output_root is not None:
        return Path(output_root) / "leaderboard.tsv"
    return _project_root(experiment) / "results" / "leaderboard.tsv"


def _relative_path(experiment: ExperimentConfig, path: Path) -> str:
    project_root = _project_root(experiment)
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _uses_think_tags(experiment: ExperimentConfig) -> bool:
    if experiment.inference.strategy == "critique_rewrite":
        return True
    return any(phase.prompt_template in THINK_TEMPLATES for phase in experiment.phases)


def _uses_python_blocks(experiment: ExperimentConfig) -> bool:
    return any(phase.prompt_template == "math_tir_boxed" for phase in experiment.phases)


def _preview_examples(phase: PhaseConfig) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for dataset in phase.dataset_refs:
        base = {
            "dataset": dataset.name,
            "schema": dataset.schema,
            "prompt_template": phase.prompt_template,
            "system_prompt": PROMPT_TEMPLATES[phase.prompt_template],
        }
        if dataset.schema in {"cot_boxed", "benchmark_only", "think_boxed"}:
            base.update(
                {
                    "problem": "Compute 2 + 2.",
                    "response": r"\boxed{4}",
                }
            )
        elif dataset.schema == "tir_boxed":
            base.update(
                {
                    "problem": "Use Python if useful to compute 3 * 3.",
                    "response": "```python\nprint(9)\n```\n\\boxed{9}",
                }
            )
        elif dataset.schema == "chosen_rejected":
            base.update(
                {
                    "problem": "What is 10 - 4?",
                    "chosen": r"<think>Subtract carefully.</think>\boxed{6}",
                    "rejected": r"\boxed{7}",
                }
            )
        elif dataset.schema == "critique_rewrite":
            base.update(
                {
                    "problem": "What is 5 + 5?",
                    "draft": r"\boxed{11}",
                    "critique": "The arithmetic is off by one.",
                    "rewrite": r"<think>Correcting the sum.</think>\boxed{10}",
                }
            )
        elif dataset.schema == "step_scores":
            base.update(
                {
                    "problem": "Evaluate 6 / 2.",
                    "steps": [
                        {"text": "6 divided by 2 is 3.", "label": 1},
                        {"text": "Therefore the answer is 4.", "label": 0},
                    ],
                    "response": r"\boxed{3}",
                }
            )
        else:
            base.update({"problem": "Compute 1 + 1.", "response": r"\boxed{2}"})
        examples.append(base)
    return examples


def _phase_metrics(experiment: ExperimentConfig, phase: PhaseConfig) -> dict[str, Any]:
    effective_batch_size = phase.per_device_batch_size * phase.gradient_accumulation_steps
    total_rows = sum(dataset.estimated_rows for dataset in phase.dataset_refs)
    estimated_steps = min(phase.max_steps, max(1, total_rows // max(1, effective_batch_size)))
    estimated_training_tokens = estimated_steps * effective_batch_size * phase.max_seq_length
    return {
        "effective_batch_size": effective_batch_size,
        "estimated_steps": estimated_steps,
        "estimated_training_tokens": estimated_training_tokens,
        "dataset_count": len(phase.dataset_refs),
        "dataset_footprint_mb": phase.dataset_footprint_mb,
        "hardware_compatible": phase.max_seq_length <= experiment.hardware_profile.max_seq_length,
        "blueprint_stub": phase.runtime == "blueprint",
    }


def execute_phase(
    experiment: ExperimentConfig,
    phase: PhaseConfig,
    output_root: str | Path | None = None,
) -> PhaseExecutionResult:
    run_root = _results_root(experiment, output_root)
    phase_dir = run_root / experiment.name / "phases" / phase.name
    manifest_path = phase_dir / "dataset_manifest.json"
    preview_path = phase_dir / "train_preview.jsonl"
    model_artifact_path = phase_dir / "checkpoint.json"
    metrics_path = phase_dir / "phase_metrics.json"

    manifest_rows = [asdict(dataset) for dataset in phase.dataset_refs]
    preview_rows = _preview_examples(phase)
    metrics = _phase_metrics(experiment, phase)
    artifact_payload = {
        "variation": experiment.name,
        "phase": phase.name,
        "base_model": experiment.base_model,
        "objective": phase.objective,
        "backend": phase.backend,
        "runtime": phase.runtime,
        "prompt_template": phase.prompt_template,
        "hyperparameters": {
            "max_seq_length": phase.max_seq_length,
            "per_device_batch_size": phase.per_device_batch_size,
            "gradient_accumulation_steps": phase.gradient_accumulation_steps,
            "learning_rate": phase.learning_rate,
            "epochs": phase.epochs,
            "max_steps": phase.max_steps,
            "packing": phase.packing,
        },
    }

    _write_json(manifest_path, manifest_rows)
    _write_jsonl(preview_path, preview_rows)
    _write_json(model_artifact_path, artifact_payload)
    _write_json(metrics_path, metrics)

    status = SCAFFOLD_STATUS
    return PhaseExecutionResult(
        name=phase.name,
        objective=phase.objective,
        runtime=phase.runtime,
        status=status,
        output_dir=_relative_path(experiment, phase_dir),
        dataset_manifest=_relative_path(experiment, manifest_path),
        preview_dataset=_relative_path(experiment, preview_path),
        model_artifact=_relative_path(experiment, model_artifact_path),
        metrics=metrics,
        notes=phase.notes,
    )


def _answer_variant(experiment: ExperimentConfig, gold_answer: str) -> str:
    extracted = extract_answer(gold_answer)
    if extracted == "1/2" and experiment.inference.strategy in {"best_of_n", "self_consistency", "mcts_prm"}:
        return "0.5"
    if extracted == "2" and experiment.inference.strategy == "mcts_prm":
        return r"\sqrt{4}"
    return extracted


def _render_response(experiment: ExperimentConfig, question: str, gold_answer: str) -> str:
    """Write the known answer in the format of a model response."""
    parts: list[str] = []
    if _uses_think_tags(experiment):
        parts.append("<think>Work through the arithmetic, then verify the final answer.</think>")
    if experiment.inference.strategy == "critique_rewrite":
        parts.append("Critique: the draft was checked for arithmetic and formatting mistakes.")
    if _uses_python_blocks(experiment):
        parts.append(f"```python\nprint({json.dumps(_answer_variant(experiment, gold_answer))})\n```")
    parts.append(f"Final answer: \\boxed{{{_answer_variant(experiment, gold_answer)}}}")
    return "\n".join(parts)


def _scaffold_latency_seconds(experiment: ExperimentConfig) -> float:
    return round(
        0.1
        + 0.015 * max(1, experiment.inference.num_samples)
        + 0.0015 * experiment.inference.max_new_tokens
        + 0.002 * experiment.inference.search_budget,
        4,
    )


def _scaffold_peak_vram_gb(experiment: ExperimentConfig) -> float:
    max_seq_length = max((phase.max_seq_length for phase in experiment.phases), default=512)
    estimate = 1.0 + 0.25 * max(1, len(experiment.phases)) + 0.05 * experiment.inference.num_samples + max_seq_length / 4096
    return round(min(float(experiment.hardware_profile.vram_gb), estimate), 4)


def _benchmark_metrics(experiment: ExperimentConfig, scores: list[Any]) -> dict[str, float]:
    """Numbers of the plumbing check. The names say it: no model has answered here."""
    metrics = aggregate_scores(scores)
    requested = set(experiment.evaluation.metrics)
    scored = ("boxed_exact", "symbolic_equivalence", "format_adherence")
    filtered = {f"scaffold_{key}": round(metrics[key], 4) for key in scored if key in requested}
    if "latency_seconds" in requested:
        filtered["estimated_latency_seconds"] = _scaffold_latency_seconds(experiment)
    if "peak_vram_gb" in requested:
        filtered["estimated_peak_vram_gb"] = _scaffold_peak_vram_gb(experiment)
    return filtered


def _average_metrics(metric_sets: list[dict[str, float]]) -> dict[str, float]:
    if not metric_sets:
        return {}
    keys = sorted({key for item in metric_sets for key in item})
    averages: dict[str, float] = {}
    for key in keys:
        values = [item[key] for item in metric_sets if key in item]
        averages[key] = round(sum(values) / len(values), 4)
    return averages


def evaluate_experiment(
    experiment: ExperimentConfig,
    output_root: str | Path | None = None,
) -> tuple[list[BenchmarkExecutionResult], dict[str, float]]:
    run_root = _results_root(experiment, output_root)
    evaluation_root = run_root / experiment.name / "evaluation"
    results: list[BenchmarkExecutionResult] = []
    aggregate_sets: list[dict[str, float]] = []

    require_think = _uses_think_tags(experiment)
    require_code = _uses_python_blocks(experiment)

    for benchmark in experiment.evaluation.benchmark_refs:
        cases = BENCHMARK_CASES[benchmark.name]
        predictions_path = evaluation_root / benchmark.name / "predictions.jsonl"
        metrics_path = evaluation_root / benchmark.name / "metrics.json"
        scored_predictions: list[dict[str, Any]] = []
        scores = []

        for case in cases:
            response = _render_response(experiment, case["question"], case["gold_answer"])
            score = score_response(
                response=response,
                gold_answer=case["gold_answer"],
                require_think=require_think,
                require_code=require_code,
            )
            scores.append(score)
            scored_predictions.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "gold_answer": case["gold_answer"],
                    "response": response,
                    "response_source": "answer key, not a model",
                    "score": score.__dict__,
                }
            )

        metrics = _benchmark_metrics(experiment, scores)
        _write_jsonl(predictions_path, scored_predictions)
        _write_json(metrics_path, metrics)
        results.append(
            BenchmarkExecutionResult(
                name=benchmark.name,
                sample_count=len(cases),
                predictions_path=_relative_path(experiment, predictions_path),
                metrics_path=_relative_path(experiment, metrics_path),
                metrics=metrics,
            )
        )
        aggregate_sets.append(metrics)

    return results, _average_metrics(aggregate_sets)


def _leaderboard_rows(result: ExperimentExecutionResult) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for phase in result.phase_results:
        rows.append(
            {
                "variation": result.variation,
                "phase": phase.name,
                "metric": "phase_status",
                "value": "1",
                "status": phase.status,
                "notes": phase.runtime,
            }
        )
    for metric, value in sorted(result.aggregate_metrics.items()):
        rows.append(
            {
                "variation": result.variation,
                "phase": "evaluation",
                "metric": metric,
                "value": f"{value:.4f}",
                "status": result.status,
                "notes": result.notes,
            }
        )
    return rows


def _write_leaderboard(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variation", "phase", "metric", "value", "status", "notes"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _read_leaderboard(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def publish_result(
    experiment: ExperimentConfig,
    result: ExperimentExecutionResult,
    output_root: str | Path | None = None,
) -> Path:
    leaderboard_path = _leaderboard_path(experiment, output_root)
    existing = [row for row in _read_leaderboard(leaderboard_path) if row["variation"] != result.variation]
    updated = sorted(existing + _leaderboard_rows(result), key=lambda row: (row["variation"], row["phase"], row["metric"]))
    _write_leaderboard(leaderboard_path, updated)
    return leaderboard_path


def execute_experiment(
    experiment: ExperimentConfig,
    output_root: str | Path | None = None,
    phase_name: str | None = None,
) -> ExperimentExecutionResult:
    run_root = _results_root(experiment, output_root)
    experiment_root = run_root / experiment.name
    experiment_root.mkdir(parents=True, exist_ok=True)

    plan = build_plan(experiment).to_dict()
    selected_phases = list(experiment.phases)
    if phase_name:
        selected = experiment.phase_by_name(phase_name)
        selected_phases = [selected]
        plan["phase_plans"] = [phase for phase in plan["phase_plans"] if phase["name"] == phase_name]

    plan_path = experiment_root / "plan.json"
    _write_json(plan_path, plan)

    phase_results = [execute_phase(experiment, phase, output_root=output_root) for phase in selected_phases]
    evaluation_results: list[BenchmarkExecutionResult] = []
    aggregate_metrics: dict[str, float] = {}
    notes = "partial phase execution" if phase_name else "full scaffold execution"

    if not phase_name:
        evaluation_results, aggregate_metrics = evaluate_experiment(experiment, output_root=output_root)

    result = ExperimentExecutionResult(
        variation=experiment.name,
        output_dir=_relative_path(experiment, experiment_root),
        plan_path=_relative_path(experiment, plan_path),
        phase_results=phase_results,
        evaluation_results=evaluation_results,
        aggregate_metrics=aggregate_metrics,
        leaderboard_path=_relative_path(experiment, _leaderboard_path(experiment, output_root)),
        status=SCAFFOLD_STATUS,
        notes=notes,
    )

    summary_path = experiment_root / "run_summary.json"
    _write_json(summary_path, result.to_dict())
    publish_result(experiment, result, output_root=output_root)
    return result


def execute_matrix(
    experiments: list[ExperimentConfig],
    output_root: str | Path | None = None,
) -> list[ExperimentExecutionResult]:
    results = [execute_experiment(experiment, output_root=output_root) for experiment in experiments]
    if results:
        leaderboard_path = _leaderboard_path(experiments[0], output_root)
        rows: list[dict[str, str]] = []
        for result in results:
            rows.extend(_leaderboard_rows(result))
        rows.sort(key=lambda row: (row["variation"], row["phase"], row["metric"]))
        _write_leaderboard(leaderboard_path, rows)
    return results