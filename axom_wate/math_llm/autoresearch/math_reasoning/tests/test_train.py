"""Tests for the train entrypoint — dry-run planning and execution."""
import json
import pytest
from pathlib import Path

from math_autoresearch.train import main as train_main


VARIATION_ROOT = Path(__file__).resolve().parents[1] / "variations"


class TestTrainDryRun:
    def test_dry_run_produces_plan(self, capsys):
        config = str(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        rc = train_main(["--config", config, "--dry-run"])
        assert rc == 0
        output = capsys.readouterr().out
        plan = json.loads(output)
        assert plan["variation"] == "sft_cot_qwen25"
        assert "phase_plans" in plan

    def test_dry_run_phase_filter(self, capsys):
        config = str(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        rc = train_main(["--config", config, "--phase", "bootstrap_sft", "--dry-run"])
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert len(plan["phase_plans"]) == 1
        assert plan["phase_plans"][0]["name"] == "bootstrap_sft"

    def test_dry_run_bad_phase(self):
        config = str(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        with pytest.raises(SystemExit, match="Unknown phase"):
            train_main(["--config", config, "--phase", "nonexistent", "--dry-run"])

    def test_non_dry_run_executes(self, capsys, tmp_path):
        config = str(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        rc = train_main(["--config", config, "--output-root", str(tmp_path)])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["variation"] == "sft_cot_qwen25"
        assert payload["status"] == "scaffold_only"
        assert payload["evaluation_results"]

    def test_phase_only_execution(self, capsys, tmp_path):
        config = str(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        rc = train_main(["--config", config, "--phase", "bootstrap_sft", "--output-root", str(tmp_path)])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert len(payload["phase_results"]) == 1
        assert payload["phase_results"][0]["name"] == "bootstrap_sft"
        assert payload["evaluation_results"] == []

    @pytest.mark.parametrize("variation_dir", sorted(VARIATION_ROOT.iterdir()))
    def test_all_variations_dry_run(self, variation_dir: Path, capsys):
        config = str(variation_dir / "experiment.json")
        rc = train_main(["--config", config, "--dry-run"])
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["variation"] == variation_dir.name
