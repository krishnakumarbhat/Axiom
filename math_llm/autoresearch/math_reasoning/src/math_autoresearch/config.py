"""Config models and loaders for the experiment matrix."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .catalog import (
    BENCHMARK_CATALOG,
    DATASET_CATALOG,
    HARDWARE_PROFILES,
    INFERENCE_STRATEGIES,
    METRIC_NAMES,
    PHASE_OBJECTIVES,
    PHASE_RUNTIMES,
    PROMPT_TEMPLATES,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class DatasetRef:
    name: str
    source: str
    split: str
    kind: str
    estimated_rows: int
    footprint_mb: int
    schema: str
    notes: str

    @classmethod
    def from_name(cls, name: str) -> "DatasetRef":
        _require(name in DATASET_CATALOG, f"Unknown dataset ref: {name}")
        raw = DATASET_CATALOG[name]
        return cls(name=name, **raw)


@dataclass(frozen=True)
class BenchmarkRef:
    name: str
    source: str
    split: str
    primary_metric: str
    notes: str

    @classmethod
    def from_name(cls, name: str) -> "BenchmarkRef":
        _require(name in BENCHMARK_CATALOG, f"Unknown benchmark ref: {name}")
        raw = BENCHMARK_CATALOG[name]
        return cls(name=name, **raw)


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    gpu: str
    vram_gb: int
    cpu: str
    system_ram_gb: int
    os: str
    max_seq_length: int
    min_seq_length: int
    max_per_device_batch_size: int
    recommended_gradient_accumulation: list[int]
    max_local_dataset_mb: int
    notes: str

    @classmethod
    def from_name(cls, name: str) -> "HardwareProfile":
        _require(name in HARDWARE_PROFILES, f"Unknown hardware profile: {name}")
        raw = HARDWARE_PROFILES[name]
        return cls(name=name, **raw)


@dataclass(frozen=True)
class JudgeConfig:
    enabled: bool
    provider: str
    mode: str
    model: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "JudgeConfig":
        raw = raw or {}
        return cls(
            enabled=bool(raw.get("enabled", False)),
            provider=str(raw.get("provider", "gemini")),
            mode=str(raw.get("mode", "ambiguous_only")),
            model=str(raw.get("model", "gemini-2.5-flash")),
        )


@dataclass(frozen=True)
class PhaseConfig:
    name: str
    objective: str
    backend: str
    runtime: str
    dataset_refs: tuple[DatasetRef, ...]
    prompt_template: str
    max_seq_length: int
    per_device_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    lora_rank: int
    lora_alpha: int
    epochs: float
    max_steps: int
    packing: bool
    notes: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PhaseConfig":
        objective = str(raw["objective"])
        runtime = str(raw.get("runtime", "implemented"))
        prompt_template = str(raw.get("prompt_template", "math_cot_boxed"))
        _require(objective in PHASE_OBJECTIVES, f"Unsupported phase objective: {objective}")
        _require(runtime in PHASE_RUNTIMES, f"Unsupported phase runtime: {runtime}")
        _require(prompt_template in PROMPT_TEMPLATES, f"Unknown prompt template: {prompt_template}")
        dataset_refs = tuple(DatasetRef.from_name(name) for name in raw.get("dataset_refs", []))
        return cls(
            name=str(raw["name"]),
            objective=objective,
            backend=str(raw.get("backend", "unsloth")),
            runtime=runtime,
            dataset_refs=dataset_refs,
            prompt_template=prompt_template,
            max_seq_length=int(raw.get("max_seq_length", 1024)),
            per_device_batch_size=int(raw.get("per_device_batch_size", 1)),
            gradient_accumulation_steps=int(raw.get("gradient_accumulation_steps", 8)),
            learning_rate=float(raw.get("learning_rate", 2e-4)),
            lora_rank=int(raw.get("lora_rank", 16)),
            lora_alpha=int(raw.get("lora_alpha", 32)),
            epochs=float(raw.get("epochs", 1.0)),
            max_steps=int(raw.get("max_steps", 600)),
            packing=bool(raw.get("packing", True)),
            notes=str(raw.get("notes", "")),
        )

    @property
    def dataset_footprint_mb(self) -> int:
        return sum(dataset.footprint_mb for dataset in self.dataset_refs)


@dataclass(frozen=True)
class InferenceConfig:
    strategy: str
    temperature: float
    top_p: float
    max_new_tokens: int
    num_samples: int
    search_budget: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "InferenceConfig":
        raw = raw or {}
        strategy = str(raw.get("strategy", "greedy"))
        _require(strategy in INFERENCE_STRATEGIES, f"Unsupported inference strategy: {strategy}")
        return cls(
            strategy=strategy,
            temperature=float(raw.get("temperature", 0.0)),
            top_p=float(raw.get("top_p", 1.0)),
            max_new_tokens=int(raw.get("max_new_tokens", 512)),
            num_samples=int(raw.get("num_samples", 1)),
            search_budget=int(raw.get("search_budget", 1)),
        )


@dataclass(frozen=True)
class EvaluationConfig:
    benchmark_refs: tuple[BenchmarkRef, ...]
    metrics: tuple[str, ...]
    llm_judge: JudgeConfig

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvaluationConfig":
        metrics = tuple(str(metric) for metric in raw.get("metrics", []))
        for metric in metrics:
            _require(metric in METRIC_NAMES, f"Unsupported metric: {metric}")
        benchmarks = tuple(BenchmarkRef.from_name(name) for name in raw.get("benchmark_refs", []))
        return cls(
            benchmark_refs=benchmarks,
            metrics=metrics,
            llm_judge=JudgeConfig.from_dict(raw.get("llm_judge")),
        )


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    base_model: str
    hardware_profile: HardwareProfile
    phases: tuple[PhaseConfig, ...]
    inference: InferenceConfig
    evaluation: EvaluationConfig
    config_path: Path

    @property
    def requires_gemini(self) -> bool:
        if self.evaluation.llm_judge.enabled:
            return True
        return any(dataset.kind == "synthetic_gemini" for phase in self.phases for dataset in phase.dataset_refs)

    @property
    def total_unique_dataset_footprint_mb(self) -> int:
        unique = {
            dataset.name: dataset
            for phase in self.phases
            for dataset in phase.dataset_refs
        }
        return sum(dataset.footprint_mb for dataset in unique.values())

    @property
    def variation_dir(self) -> Path:
        return self.config_path.parent

    def phase_by_name(self, phase_name: str) -> PhaseConfig:
        for phase in self.phases:
            if phase.name == phase_name:
                return phase
        raise KeyError(f"Unknown phase for {self.name}: {phase_name}")


def validate_experiment(experiment: ExperimentConfig) -> None:
    hardware = experiment.hardware_profile
    for phase in experiment.phases:
        _require(
            phase.max_seq_length <= hardware.max_seq_length,
            f"{experiment.name}/{phase.name} exceeds hardware max_seq_length",
        )
        _require(
            phase.max_seq_length >= hardware.min_seq_length,
            f"{experiment.name}/{phase.name} is below the useful minimum sequence length",
        )
        _require(
            phase.per_device_batch_size <= hardware.max_per_device_batch_size,
            f"{experiment.name}/{phase.name} exceeds hardware batch size",
        )
        _require(phase.gradient_accumulation_steps >= 1, f"{experiment.name}/{phase.name} has invalid accumulation")
        _require(phase.lora_rank >= 1, f"{experiment.name}/{phase.name} must use positive LoRA rank")

    _require(experiment.evaluation.benchmark_refs, f"{experiment.name} must have at least one benchmark")
    _require(experiment.evaluation.metrics, f"{experiment.name} must have at least one metric")


def load_experiment(config_path: str | Path) -> ExperimentConfig:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    experiment = ExperimentConfig(
        name=str(raw["name"]),
        description=str(raw["description"]),
        base_model=str(raw["base_model"]),
        hardware_profile=HardwareProfile.from_name(str(raw["hardware_profile"])),
        phases=tuple(PhaseConfig.from_dict(item) for item in raw.get("phases", [])),
        inference=InferenceConfig.from_dict(raw.get("inference")),
        evaluation=EvaluationConfig.from_dict(raw.get("evaluation", {})),
        config_path=path,
    )
    validate_experiment(experiment)
    return experiment


def discover_experiments(variation_root: str | Path) -> list[ExperimentConfig]:
    root = Path(variation_root)
    configs = sorted(root.glob("*/experiment.json"))
    return [load_experiment(path) for path in configs]