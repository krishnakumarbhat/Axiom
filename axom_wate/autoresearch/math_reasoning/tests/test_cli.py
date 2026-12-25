"""Tests for the CLI module — all subcommands."""
import json
import pytest
from pathlib import Path

from math_autoresearch.cli import main as cli_main


class TestValidateCommand:
    def test_validate(self, capsys):
        rc = cli_main(["validate"])
        assert rc == 0
        output = json.loads(capsys.readouterr().out)
        assert output["validated"] == 13
        assert len(output["variations"]) == 13


class TestMatrixCommand:
    def test_matrix(self, capsys):
        rc = cli_main(["matrix"])
        assert rc == 0
        output = json.loads(capsys.readouterr().out)
        assert isinstance(output, list)
        assert len(output) == 13
        names = {entry["variation"] for entry in output}
        assert "sft_cot_qwen25" in names


class TestPlanCommand:
    def test_plan_single(self, capsys):
        rc = cli_main(["plan", "--variation", "sft_cot_qwen25"])
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["variation"] == "sft_cot_qwen25"

    def test_plan_all(self, capsys):
        rc = cli_main(["plan", "--all"])
        assert rc == 0
        plans = json.loads(capsys.readouterr().out)
        assert isinstance(plans, list)
        assert len(plans) == 13

    def test_plan_unknown_variation(self):
        with pytest.raises(SystemExit, match="Unknown variation"):
            cli_main(["plan", "--variation", "nonexistent"])

    def test_plan_requires_variation_or_all(self):
        with pytest.raises(SystemExit):
            cli_main(["plan"])


class TestScoreCommand:
    def test_score_exact(self, capsys):
        rc = cli_main(["score", "--gold", r"\boxed{42}", "--response", r"The answer is \boxed{42}"])
        assert rc == 0
        score = json.loads(capsys.readouterr().out)
        assert score["boxed_exact"] is True
        assert score["symbolic_equivalence"] is True

    def test_score_with_think(self, capsys):
        rc = cli_main([
            "score",
            "--gold", r"\boxed{1}",
            "--response", r"<think>ok</think>\boxed{1}",
            "--require-think",
        ])
        assert rc == 0
        score = json.loads(capsys.readouterr().out)
        assert score["format_adherence"] is True

    def test_score_symbolic(self, capsys):
        rc = cli_main(["score", "--gold", r"\boxed{1/2}", "--response", r"\boxed{0.5}"])
        assert rc == 0
        score = json.loads(capsys.readouterr().out)
        assert score["symbolic_equivalence"] is True


class TestRunCommand:
    def test_run_single(self, capsys, tmp_path):
        rc = cli_main(["run", "--variation", "sft_cot_qwen25", "--output-root", str(tmp_path)])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["variation"] == "sft_cot_qwen25"
        assert payload["status"] == "scaffold_only"
        assert payload["aggregate_metrics"]

    def test_run_all(self, capsys, tmp_path):
        rc = cli_main(["run", "--all", "--output-root", str(tmp_path)])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["executed"] == 13
        assert len(payload["variations"]) == 13
        assert Path(tmp_path / "leaderboard.tsv").exists()

    def test_run_unknown_variation(self):
        with pytest.raises(SystemExit, match="Unknown variation"):
            cli_main(["run", "--variation", "nonexistent"])
