"""Turn variation configs into explicit run plans and warnings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .config import ExperimentConfig, PhaseConfig
from .search import describe_search, estimate_search_cost


@dataclass(frozen=True)
class PhasePlan:
    name: str
    objective: str
    backend: str
    runtime: str
    dataset_refs: list[str]
    dataset_footprint_mb: int
    prompt_template: str
    command_preview: list[str]
    warnings: list[str]


@dataclass(frozen=True)
class ExperimentPlan:
    variation: str
    description: str
    base_model: str
    hardware_profile: str
    total_unique_dataset_footprint_mb: int
    requires_gemini: bool
    extras: list[str]
    manual_steps: list[str]
    search_notes: list[str]
    search_cost: dict[str, int]
    warnings: list[str]
    phase_plans: list[PhasePlan]

    def to_dict(self) -> dict:
        payload = asdict(self)
        return payload


def _command_preview(experiment: ExperimentConfig, phase: PhaseConfig) -> list[str]:
    project_root = experiment.config_path.parents[2]
    relative_config = experiment.config_path.relative_to(project_root)
    return [
        "uv sync --extra train" if phase.runtime == "implemented" else "uv sync",
        (
            "env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -m math_autoresearch.train "
            f"--config {relative_config.as_posix()} --phase {phase.name} --dry-run"
        ),
        (
            "env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -m math_autoresearch.train "
            f"--config {relative_config.as_posix()} --phase {phase.name}"
        ),
    ]


def _phase_warnings(experiment: ExperimentConfig, phase: PhaseConfig) -> list[str]:
    hardware = experiment.hardware_profile
    warnings: list[str] = []
    if phase.dataset_footprint_mb > hardware.max_local_dataset_mb:
        warnings.append("Dataset footprint exceeds the local target; stream or subsample.")
    if phase.max_seq_length > hardware.max_seq_length:
        warnings.append("Sequence length exceeds the hardware profile.")
    if phase.per_device_batch_size > hardware.max_per_device_batch_size:
        warnings.append("Per-device batch size exceeds the hardware profile.")
    if phase.objective == "orpo" and phase.backend != "unsloth":
        warnings.append("ORPO without Unsloth or strong quantization is risky on 4GB VRAM.")
    if phase.objective in {"grpo", "prm"}:
        warnings.append("This phase is a scaffold and likely needs CPU offload or custom trainer glue.")
    return warnings


def build_plan(experiment: ExperimentConfig) -> ExperimentPlan:
    extras: list[str] = []
    manual_steps: list[str] = []
    warnings: list[str] = []

    if experiment.phases:
        extras.append("train")
    if experiment.requires_gemini:
        extras.append("judge")
    if any(phase.backend == "unsloth" for phase in experiment.phases):
        manual_steps.append(
            "Install Unsloth manually for live fine-tuning: pip install \"unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git\""
        )
    if experiment.total_unique_dataset_footprint_mb > experiment.hardware_profile.max_local_dataset_mb:
        warnings.append("The combined dataset footprint is above the 1GB local target. Prefer streaming or smaller subsets.")

    phase_plans: list[PhasePlan] = []
    for phase in experiment.phases:
        phase_plans.append(
            PhasePlan(
                name=phase.name,
                objective=phase.objective,
                backend=phase.backend,
                runtime=phase.runtime,
                dataset_refs=[dataset.name for dataset in phase.dataset_refs],
                dataset_footprint_mb=phase.dataset_footprint_mb,
                prompt_template=phase.prompt_template,
                command_preview=_command_preview(experiment, phase),
                warnings=_phase_warnings(experiment, phase),
            )
        )

    return ExperimentPlan(
        variation=experiment.name,
        description=experiment.description,
        base_model=experiment.base_model,
        hardware_profile=experiment.hardware_profile.name,
        total_unique_dataset_footprint_mb=experiment.total_unique_dataset_footprint_mb,
        requires_gemini=experiment.requires_gemini,
        extras=sorted(set(extras)),
        manual_steps=manual_steps,
        search_notes=describe_search(experiment),
        search_cost=estimate_search_cost(experiment),
        warnings=warnings,
        phase_plans=phase_plans,
    )


def write_plan(plan: ExperimentPlan, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.write_text(__import__("json").dumps(plan.to_dict(), indent=2), encoding="utf-8")
    return path