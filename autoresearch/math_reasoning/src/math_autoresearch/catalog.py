"""Catalogs for shared datasets, hardware profiles, prompts, and benchmarks."""

from __future__ import annotations

HARDWARE_PROFILES = {
    "edge_rtx3050_4gb_linux": {
        "gpu": "NVIDIA RTX 3050 Mobile",
        "vram_gb": 4,
        "cpu": "Intel i5 class",
        "system_ram_gb": 16,
        "os": "Linux",
        "max_seq_length": 1024,
        "min_seq_length": 512,
        "max_per_device_batch_size": 2,
        "recommended_gradient_accumulation": [4, 8],
        "max_local_dataset_mb": 1000,
        "notes": "Designed for NF4 QLoRA, CPU offload when needed, and short-context math runs.",
    }
}

DATASET_CATALOG = {
    "gsm8k_train": {
        "source": "openai/gsm8k",
        "split": "train",
        "kind": "huggingface",
        "estimated_rows": 7473,
        "footprint_mb": 18,
        "schema": "cot_boxed",
        "notes": "Stable arithmetic baseline and teacher seed set.",
    },
    "gsm8k_test_seed": {
        "source": "openai/gsm8k",
        "split": "test",
        "kind": "huggingface",
        "estimated_rows": 1319,
        "footprint_mb": 4,
        "schema": "benchmark_only",
        "notes": "Held-out evaluation slice. Use only for benchmarking.",
    },
    "metamathqa_50k": {
        "source": "meta-math/MetaMathQA",
        "split": "train[:50000]",
        "kind": "huggingface",
        "estimated_rows": 50000,
        "footprint_mb": 40,
        "schema": "cot_boxed",
        "notes": "Low-footprint subset for quick SFT runs.",
    },
    "metamathqa_200k": {
        "source": "meta-math/MetaMathQA",
        "split": "train[:200000]",
        "kind": "huggingface",
        "estimated_rows": 200000,
        "footprint_mb": 150,
        "schema": "cot_boxed",
        "notes": "Higher-yield CoT subset kept well below the 1GB target.",
    },
    "openmathinstruct_tir_50k": {
        "source": "nvidia/OpenMathInstruct-1",
        "split": "train[:50000]",
        "kind": "huggingface",
        "estimated_rows": 50000,
        "footprint_mb": 160,
        "schema": "tir_boxed",
        "notes": "Tool-integrated reasoning subset with code blocks.",
    },
    "openmathinstruct_tir_200k": {
        "source": "nvidia/OpenMathInstruct-1",
        "split": "train[:200000]",
        "kind": "huggingface",
        "estimated_rows": 200000,
        "footprint_mb": 470,
        "schema": "tir_boxed",
        "notes": "Large streamed TIR subset for hybrid runs.",
    },
    "gemini_verified_gsm8k": {
        "source": "generated/gemini_verified_gsm8k.jsonl",
        "split": "local",
        "kind": "synthetic_gemini",
        "estimated_rows": 15000,
        "footprint_mb": 80,
        "schema": "think_boxed",
        "notes": "Teacher-generated trajectories filtered by code verification.",
    },
    "student_failure_pairs": {
        "source": "generated/student_failure_pairs.jsonl",
        "split": "local",
        "kind": "preference_pairs",
        "estimated_rows": 12000,
        "footprint_mb": 70,
        "schema": "chosen_rejected",
        "notes": "Chosen/rejected traces mined from student failures for ORPO.",
    },
    "self_refine_pairs": {
        "source": "generated/self_refine_pairs.jsonl",
        "split": "local",
        "kind": "synthetic_gemini",
        "estimated_rows": 12000,
        "footprint_mb": 65,
        "schema": "critique_rewrite",
        "notes": "Teacher critiques and rewrites student traces.",
    },
    "prm_step_labels": {
        "source": "generated/prm_step_labels.jsonl",
        "split": "local",
        "kind": "prm_labels",
        "estimated_rows": 25000,
        "footprint_mb": 95,
        "schema": "step_scores",
        "notes": "Per-step positive/negative labels for a small process reward model.",
    },
}

BENCHMARK_CATALOG = {
    "gsm8k_test": {
        "source": "openai/gsm8k",
        "split": "test",
        "primary_metric": "boxed_exact",
        "notes": "Primary arithmetic benchmark.",
    },
    "math500": {
        "source": "HuggingFaceH4/MATH-500",
        "split": "test",
        "primary_metric": "symbolic_equivalence",
        "notes": "Hard symbolic benchmark with more expression equivalence cases.",
    },
    "aime24": {
        "source": "Maxwell-Jia/AIME_2024",
        "split": "test",
        "primary_metric": "boxed_exact",
        "notes": "Search-heavy reasoning benchmark.",
    },
    "aime25_mini": {
        "source": "local/aime25_mini.jsonl",
        "split": "test",
        "primary_metric": "boxed_exact",
        "notes": "Small local slice for fast edge-hardware regression checks.",
    },
}

PROMPT_TEMPLATES = {
    "math_cot_boxed": (
        "You are a concise mathematical reasoner. Solve step by step and end with a single "
        "final answer inside \\boxed{} ."
    ),
    "math_think_boxed": (
        "You are an expert mathematical logician. Put all intermediate reasoning inside <think> "
        "and </think> tags, then output the final answer in LaTeX inside \\boxed{} ."
    ),
    "math_tir_boxed": (
        "You may solve the problem either with reasoning or with short Python code. If code is "
        "used, wrap it in fenced python blocks. End with a single final answer in \\boxed{} ."
    ),
    "self_refine": (
        "First solve the problem. Then critique your own solution, correct any mistakes, and produce "
        "a final rewritten answer ending in \\boxed{} ."
    ),
    "teacher_distillation": (
        "Produce a fully explicit solution. Use <think> tags for the reasoning trace, show arithmetic "
        "carefully, and end with the verified answer in \\boxed{} ."
    ),
    "judge_math_reasoning": (
        "You are grading a mathematical solution. Return strict JSON with correctness, faithfulness, "
        "coherence, and a short rationale. Prefer symbolic equivalence over literal string equality."
    ),
}

INFERENCE_STRATEGIES = {
    "greedy",
    "best_of_n",
    "self_consistency",
    "critique_rewrite",
    "mcts_prm",
}

PHASE_OBJECTIVES = {
    "sft",
    "orpo",
    "grpo",
    "prm",
    "distill",
}

PHASE_RUNTIMES = {"implemented", "blueprint"}

METRIC_NAMES = {
    "boxed_exact",
    "symbolic_equivalence",
    "format_adherence",
    "tool_exec_pass_rate",
    "latency_seconds",
    "peak_vram_gb",
    "gemini_judge_score",
}