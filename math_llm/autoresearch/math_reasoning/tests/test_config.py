"""Tests for config loading, validation, and discovery."""
import json
import pytest
from pathlib import Path

from math_autoresearch.config import (
    BenchmarkRef,
    DatasetRef,
    EvaluationConfig,
    ExperimentConfig,
    HardwareProfile,
    InferenceConfig,
    JudgeConfig,
    PhaseConfig,
    discover_experiments,
    load_experiment,
    validate_experiment,
)


VARIATION_ROOT = Path(__file__).resolve().parents[1] / "variations"


class TestDatasetRef:
    def test_known_dataset(self):
        ref = DatasetRef.from_name("gsm8k_train")
        assert ref.name == "gsm8k_train"
        assert ref.estimated_rows > 0

    def test_unknown_dataset(self):
        with pytest.raises(ValueError, match="Unknown dataset ref"):
            DatasetRef.from_name("nonexistent_dataset")


class TestBenchmarkRef:
    def test_known_benchmark(self):
        ref = BenchmarkRef.from_name("gsm8k_test")
        assert ref.name == "gsm8k_test"

    def test_unknown_benchmark(self):
        with pytest.raises(ValueError, match="Unknown benchmark ref"):
            BenchmarkRef.from_name("nonexistent_benchmark")


class TestHardwareProfile:
    def test_known_profile(self):
        profile = HardwareProfile.from_name("edge_rtx3050_4gb_linux")
        assert profile.vram_gb == 4
        assert profile.max_seq_length >= 512

    def test_unknown_profile(self):
        with pytest.raises(ValueError, match="Unknown hardware profile"):
            HardwareProfile.from_name("nonexistent_profile")


class TestJudgeConfig:
    def test_defaults(self):
        judge = JudgeConfig.from_dict(None)
        assert judge.enabled is False
        assert judge.provider == "gemini"

    def test_explicit(self):
        judge = JudgeConfig.from_dict({"enabled": True, "model": "test-model"})
        assert judge.enabled is True
        assert judge.model == "test-model"


class TestPhaseConfig:
    def test_valid_phase(self):
        phase = PhaseConfig.from_dict({
            "name": "test_sft",
            "objective": "sft",
            "dataset_refs": ["gsm8k_train"],
        })
        assert phase.name == "test_sft"
        assert phase.objective == "sft"
        assert len(phase.dataset_refs) == 1
        assert phase.dataset_footprint_mb > 0

    def test_bad_objective(self):
        with pytest.raises(ValueError, match="Unsupported phase objective"):
            PhaseConfig.from_dict({"name": "x", "objective": "bogus"})

    def test_bad_runtime(self):
        with pytest.raises(ValueError, match="Unsupported phase runtime"):
            PhaseConfig.from_dict({"name": "x", "objective": "sft", "runtime": "bogus"})

    def test_bad_template(self):
        with pytest.raises(ValueError, match="Unknown prompt template"):
            PhaseConfig.from_dict({"name": "x", "objective": "sft", "prompt_template": "bogus"})


class TestInferenceConfig:
    def test_defaults(self):
        config = InferenceConfig.from_dict(None)
        assert config.strategy == "greedy"
        assert config.temperature == 0.0

    def test_bad_strategy(self):
        with pytest.raises(ValueError, match="Unsupported inference strategy"):
            InferenceConfig.from_dict({"strategy": "bogus"})


class TestEvaluationConfig:
    def test_valid(self):
        config = EvaluationConfig.from_dict({
            "benchmark_refs": ["gsm8k_test"],
            "metrics": ["boxed_exact"],
        })
        assert len(config.benchmark_refs) == 1
        assert config.metrics == ("boxed_exact",)

    def test_bad_metric(self):
        with pytest.raises(ValueError, match="Unsupported metric"):
            EvaluationConfig.from_dict({"metrics": ["bogus_metric"]})


class TestLoadExperiment:
    @pytest.mark.parametrize("variation_dir", sorted(VARIATION_ROOT.iterdir()))
    def test_load_all_variations(self, variation_dir: Path):
        config_path = variation_dir / "experiment.json"
        assert config_path.exists(), f"Missing experiment.json in {variation_dir.name}"
        experiment = load_experiment(config_path)
        assert experiment.name == variation_dir.name
        assert experiment.base_model
        assert experiment.evaluation.benchmark_refs


class TestDiscoverExperiments:
    def test_discovers_all(self):
        experiments = discover_experiments(VARIATION_ROOT)
        assert len(experiments) == 13

    def test_all_valid(self):
        for experiment in discover_experiments(VARIATION_ROOT):
            validate_experiment(experiment)


class TestExperimentProperties:
    @pytest.fixture
    def sft_experiment(self):
        return load_experiment(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")

    def test_requires_gemini(self, sft_experiment):
        # sft_cot_qwen25 has llm_judge enabled
        assert sft_experiment.requires_gemini is True

    def test_total_unique_dataset_footprint(self, sft_experiment):
        assert sft_experiment.total_unique_dataset_footprint_mb > 0

    def test_variation_dir(self, sft_experiment):
        assert sft_experiment.variation_dir.name == "sft_cot_qwen25"

    def test_phase_by_name(self, sft_experiment):
        phase = sft_experiment.phase_by_name("bootstrap_sft")
        assert phase.objective == "sft"

    def test_phase_by_name_missing(self, sft_experiment):
        with pytest.raises(KeyError, match="Unknown phase"):
            sft_experiment.phase_by_name("nonexistent")
