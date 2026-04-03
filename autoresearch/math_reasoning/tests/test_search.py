"""Tests for the search helpers."""
import pytest
from pathlib import Path

from math_autoresearch.config import load_experiment
from math_autoresearch.search import describe_search, estimate_search_cost


VARIATION_ROOT = Path(__file__).resolve().parents[1] / "variations"


class TestDescribeSearch:
    def test_greedy(self):
        exp = load_experiment(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        notes = describe_search(exp)
        assert len(notes) >= 1
        assert "deterministic" in notes[0].lower()

    def test_best_of_n(self):
        exp = load_experiment(VARIATION_ROOT / "best_of_n_search" / "experiment.json")
        notes = describe_search(exp)
        assert any("candidates" in n.lower() or "candidate" in n.lower() for n in notes)

    def test_mcts_prm(self):
        exp = load_experiment(VARIATION_ROOT / "mcts_prm_guided" / "experiment.json")
        notes = describe_search(exp)
        assert any("search budget" in n.lower() or "budget" in n.lower() for n in notes)


class TestEstimateSearchCost:
    def test_greedy_cost(self):
        exp = load_experiment(VARIATION_ROOT / "sft_cot_qwen25" / "experiment.json")
        cost = estimate_search_cost(exp)
        assert cost["parallel_generations"] == 1

    def test_best_of_n_cost(self):
        exp = load_experiment(VARIATION_ROOT / "best_of_n_search" / "experiment.json")
        cost = estimate_search_cost(exp)
        assert cost["parallel_generations"] >= 2

    @pytest.mark.parametrize("variation_dir", sorted(VARIATION_ROOT.iterdir()))
    def test_all_variations_have_cost(self, variation_dir: Path):
        exp = load_experiment(variation_dir / "experiment.json")
        cost = estimate_search_cost(exp)
        assert "parallel_generations" in cost
        assert "search_budget" in cost
