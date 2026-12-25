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
        assert result.status == "scaffold_only"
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


class TestNoFakeResults:
    """A run without a model must not look like a measurement."""

    def test_no_row_is_called_completed_or_measured(self, tmp_path):
        experiments = [load_experiment(p) for p in sorted(VARIATION_ROOT.glob("*/experiment.json"))]
        execute_matrix(experiments, output_root=tmp_path)
        lines = (tmp_path / "leaderboard.tsv").read_text(encoding="utf-8").splitlines()
        rows = [dict(zip(lines[0].split("\t"), line.split("\t"))) for line in lines[1:]]
        assert len({row["variation"] for row in rows}) == 13
        assert {row["status"] for row in rows} == {"scaffold_only"}
        names = {row["metric"] for row in rows if row["phase"] == "evaluation"}
        assert names and all(name.startswith(("scaffold_", "estimated_")) for name in names)

    def test_predictions_name_their_source(self, tmp_path):
        experiment = load_experiment(VARIATION_ROOT / "grpo_lite_rule_reward" / "experiment.json")
        execute_experiment(experiment, output_root=tmp_path)
        files = list(tmp_path.rglob("predictions.jsonl"))
        rows = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines()]
        assert rows and all(row["response_source"] == "answer key, not a model" for row in rows)
