"""Tests for the executable local runtime."""

import json
from pathlib import Path

from math_autoresearch.config import load_experiment
from math_autoresearch.runtime import execute_experiment, execute_matrix


VARIATION_ROOT = Path(__file__).resolve().parents[1] / "variations"


class TestExecuteExperiment:
    def test_full_execution_writes_artifacts(self, tmp_path):
        experiment = load_experiment(VARIATION_ROOT / "sft_tir_qwen25" / "experiment.json")
        result = execute_experiment(experiment, output_root=tmp_path)
        assert result.status == "completed"
        assert result.phase_results
        assert result.evaluation_results
        manifest_path = tmp_path / experiment.name / "phases" / result.phase_results[0].name / "dataset_manifest.json"
        assert manifest_path.exists()
        metrics_path = tmp_path / experiment.name / "evaluation" / result.evaluation_results[0].name / "metrics.json"
        assert metrics_path.exists()
        metrics = json.loads(metrics_path.read_text())
        assert metrics

    def test_phase_only_execution_skips_evaluation(self, tmp_path):
        experiment = load_experiment(VARIATION_ROOT / "mix_sft_orpo" / "experiment.json")
        result = execute_experiment(experiment, output_root=tmp_path, phase_name="bootstrap_sft")
        assert len(result.phase_results) == 1
        assert result.evaluation_results == []
        assert result.aggregate_metrics == {}


class TestExecuteMatrix:
    def test_matrix_execution_publishes_leaderboard(self, tmp_path):
        experiments = [
            load_experiment(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json"),
            load_experiment(VARIATION_ROOT / "best_of_n_search" / "experiment.json"),
        ]
        results = execute_matrix(experiments, output_root=tmp_path)
        assert len(results) == 2
        leaderboard_path = tmp_path / "leaderboard.tsv"
        assert leaderboard_path.exists()
        leaderboard = leaderboard_path.read_text(encoding="utf-8")
        assert "sft_cot_qwen25" in leaderboard
        assert "best_of_n_search" in leaderboard