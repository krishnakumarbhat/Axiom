"""Tests for the planner module — plan generation for all variations."""
import pytest
from pathlib import Path

from math_autoresearch.config import discover_experiments, load_experiment
from math_autoresearch.planner import build_plan, ExperimentPlan, PhasePlan


VARIATION_ROOT = Path(__file__).resolve().parents[1] / "variations"


class TestBuildPlan:
    @pytest.mark.parametrize("variation_dir", sorted(VARIATION_ROOT.iterdir()))
    def test_plan_all_variations(self, variation_dir: Path):
        experiment = load_experiment(variation_dir / "experiment.json")
        plan = build_plan(experiment)
        assert isinstance(plan, ExperimentPlan)
        assert plan.variation == experiment.name
        assert plan.hardware_profile == "edge_rtx3050_4gb_linux"

    def test_plan_has_phase_plans(self):
        experiment = load_experiment(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        plan = build_plan(experiment)
        assert len(plan.phase_plans) == len(experiment.phases)
        for pp in plan.phase_plans:
            assert isinstance(pp, PhasePlan)
            assert pp.command_preview  # Should have at least one command

    def test_inference_only_no_phases(self):
        experiment = load_experiment(VARIATION_ROOT / "best_of_n_search" / "experiment.json")
        plan = build_plan(experiment)
        assert len(plan.phase_plans) == 0
        assert "train" not in plan.extras

    def test_train_extra_added(self):
        experiment = load_experiment(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        plan = build_plan(experiment)
        assert "train" in plan.extras

    def test_gemini_extra(self):
        experiment = load_experiment(VARIATION_ROOT / "sft_think_qwen25" / "experiment.json")
        plan = build_plan(experiment)
        if experiment.requires_gemini:
            assert "judge" in plan.extras

    def test_to_dict(self):
        experiment = load_experiment(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        plan = build_plan(experiment)
        d = plan.to_dict()
        assert isinstance(d, dict)
        assert "variation" in d
        assert "phase_plans" in d

    def test_search_notes_present(self):
        experiment = load_experiment(VARIATION_ROOT / "mcts_prm_guided" / "experiment.json")
        plan = build_plan(experiment)
        assert plan.search_notes  # mcts should have notes

    def test_command_preview_uses_clean_env(self):
        experiment = load_experiment(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        plan = build_plan(experiment)
        for pp in plan.phase_plans:
            # command preview should include the PYTHONNOUSERSITE prefix
            cmd_text = " ".join(pp.command_preview)
            assert "PYTHONNOUSERSITE=1" in cmd_text


class TestPhaseWarnings:
    def test_grpo_warning(self):
        experiment = load_experiment(VARIATION_ROOT / "grpo_lite_rule_reward" / "experiment.json")
        plan = build_plan(experiment)
        for pp in plan.phase_plans:
            if pp.objective in ("grpo", "prm"):
                assert any("scaffold" in w.lower() or "offload" in w.lower() for w in pp.warnings)
