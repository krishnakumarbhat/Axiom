"""Helpers for describing inference-time search under tight hardware budgets."""

from __future__ import annotations

from .config import ExperimentConfig


def describe_search(experiment: ExperimentConfig) -> list[str]:
    strategy = experiment.inference.strategy
    inference = experiment.inference
    if strategy == "greedy":
        return ["Single deterministic decode."]
    if strategy == "best_of_n":
        return [
            f"Generate {inference.num_samples} candidates.",
            "Pick the highest-scoring candidate with symbolic or judge-based reranking.",
        ]
    if strategy == "self_consistency":
        return [
            f"Sample {inference.num_samples} reasoning traces.",
            "Use majority vote over normalized final answers.",
        ]
    if strategy == "critique_rewrite":
        return [
            "Generate an initial solution.",
            "Ask the model or teacher to critique the solution.",
            "Rewrite and rescore the final answer.",
        ]
    if strategy == "mcts_prm":
        return [
            f"Allocate a search budget of {inference.search_budget} node expansions.",
            "Expand candidate next steps with the policy model.",
            "Use a PRM or heuristic step scorer to guide rollouts.",
            "Offload the tree bookkeeping to CPU RAM when possible.",
        ]
    return [f"Unknown strategy {strategy}"]


def estimate_search_cost(experiment: ExperimentConfig) -> dict[str, int]:
    inference = experiment.inference
    if inference.strategy == "greedy":
        return {"parallel_generations": 1, "search_budget": 1}
    if inference.strategy in {"best_of_n", "self_consistency"}:
        return {"parallel_generations": inference.num_samples, "search_budget": inference.num_samples}
    if inference.strategy == "critique_rewrite":
        return {"parallel_generations": 2, "search_budget": 2}
    if inference.strategy == "mcts_prm":
        return {"parallel_generations": max(2, inference.num_samples), "search_budget": inference.search_budget}
    return {"parallel_generations": 1, "search_budget": 1}