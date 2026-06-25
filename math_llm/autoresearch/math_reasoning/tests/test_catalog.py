"""Tests for the catalog module — completeness and consistency checks."""
import pytest
from math_autoresearch.catalog import (
    BENCHMARK_CATALOG,
    DATASET_CATALOG,
    HARDWARE_PROFILES,
    INFERENCE_STRATEGIES,
    METRIC_NAMES,
    PHASE_OBJECTIVES,
    PHASE_RUNTIMES,
    PROMPT_TEMPLATES,
)


class TestHardwareProfiles:
    def test_edge_profile_exists(self):
        assert "edge_rtx3050_4gb_linux" in HARDWARE_PROFILES

    def test_profile_fields(self):
        profile = HARDWARE_PROFILES["edge_rtx3050_4gb_linux"]
        assert profile["vram_gb"] == 4
        assert isinstance(profile["max_seq_length"], int)
        assert isinstance(profile["recommended_gradient_accumulation"], list)


class TestDatasetCatalog:
    def test_minimum_count(self):
        assert len(DATASET_CATALOG) >= 10

    @pytest.mark.parametrize("name", list(DATASET_CATALOG))
    def test_required_keys(self, name):
        entry = DATASET_CATALOG[name]
        for key in ("source", "split", "kind", "estimated_rows", "footprint_mb", "schema", "notes"):
            assert key in entry, f"{name} missing key '{key}'"

    def test_positive_rows(self):
        for name, entry in DATASET_CATALOG.items():
            assert entry["estimated_rows"] > 0, f"{name} has non-positive rows"


class TestBenchmarkCatalog:
    def test_minimum_count(self):
        assert len(BENCHMARK_CATALOG) >= 4

    @pytest.mark.parametrize("name", list(BENCHMARK_CATALOG))
    def test_required_keys(self, name):
        entry = BENCHMARK_CATALOG[name]
        for key in ("source", "split", "primary_metric", "notes"):
            assert key in entry, f"{name} missing key '{key}'"

    def test_primary_metric_is_known(self):
        for name, entry in BENCHMARK_CATALOG.items():
            assert entry["primary_metric"] in METRIC_NAMES, (
                f"{name} uses unknown metric: {entry['primary_metric']}"
            )


class TestPromptTemplates:
    def test_minimum_count(self):
        assert len(PROMPT_TEMPLATES) >= 6

    def test_all_nonempty(self):
        for name, template in PROMPT_TEMPLATES.items():
            assert len(template) > 20, f"Template '{name}' is too short"


class TestSets:
    def test_inference_strategies_type(self):
        assert isinstance(INFERENCE_STRATEGIES, set)
        assert "greedy" in INFERENCE_STRATEGIES
        assert "mcts_prm" in INFERENCE_STRATEGIES

    def test_phase_objectives(self):
        assert "sft" in PHASE_OBJECTIVES
        assert "orpo" in PHASE_OBJECTIVES

    def test_phase_runtimes(self):
        assert "implemented" in PHASE_RUNTIMES
        assert "blueprint" in PHASE_RUNTIMES

    def test_metric_names(self):
        assert "boxed_exact" in METRIC_NAMES
        assert "symbolic_equivalence" in METRIC_NAMES
