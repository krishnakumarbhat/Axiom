import json
import time
import os
import gc
import sys
import subprocess
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict

@dataclass
class ExperimentConfig:
    phase: str  # "sft" or "rl"
    lora_r: int = 8
    use_dora: bool = False
    freeze_layers: int = 0
    freeze_embeddings: bool = False
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 1
    grad_accum: int = 4
    max_seq_length: int = 512
    rl_algorithm: str = ""
    rl_episodes: int = 50
    description: str = ""
    best_sft_adapter: str = ""

SFT_VARIATIONS = [
    ExperimentConfig(phase="sft", lora_r=8, use_dora=False, freeze_layers=0,
                     freeze_embeddings=False, description="baseline lora_r=8"),
    ExperimentConfig(phase="sft", lora_r=16, use_dora=True, freeze_layers=0,
                     freeze_embeddings=False, description="lora_r=16 dora"),
    ExperimentConfig(phase="sft", lora_r=32, use_dora=False, freeze_layers=0,
                     freeze_embeddings=True, description="lora_r=32 freeze_emb"),
    ExperimentConfig(phase="sft", lora_r=64, use_dora=True, freeze_layers=0,
                     freeze_embeddings=True, description="lora_r=64 dora freeze_emb"),
    ExperimentConfig(phase="sft", lora_r=8, use_dora=True, freeze_layers=4,
                     freeze_embeddings=True, description="lora_r=8 dora freeze_4layers+emb"),
]

RL_ALGORITHMS = [
    "gRPO", "DQN", "SARSA", "MCTS", "PPO", "SAC", "REINFORCE", "A2C", "TD3", "CEM"
]

def generate_dataset(data_dir: str = "data"):
    from src.dataset_gen import CurriculumDatasetGenerator
    gen = CurriculumDatasetGenerator(seed=42)
    gen.generate_all(data_dir)
    print(f"Dataset generated in {data_dir}/")

def run_sft_experiment(config: ExperimentConfig) -> Dict[str, Any]:
    from src.training_pipeline import QLoRATrainer, run_experiment
    train_config = {
        "model_path": "model_cache",
        "local_weights": "model.safetensors",
        "lora_r": config.lora_r,
        "use_dora": config.use_dora,
        "freeze_layers": config.freeze_layers,
        "freeze_embeddings": config.freeze_embeddings,
        "learning_rate": config.learning_rate,
        "num_epochs": config.num_epochs,
        "batch_size": config.batch_size,
        "grad_accum": config.grad_accum,
        "max_seq_length": config.max_seq_length,
        "output_dir": f"outputs/sft_r{config.lora_r}_{'dora' if config.use_dora else 'lora'}_f{config.freeze_layers}",
        "data_dir": "data",
    }
    metrics = run_experiment(train_config)
    return metrics

def run_rl_experiment(config: ExperimentConfig) -> Dict[str, Any]:
    from src.sympy_mdp_env import TaylorSwimmingSheetMDP
    from src.rl_algorithms import train_rl_algorithm, GRPO_CONFIGS
    from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM
    from peft import PeftModel
    env = TaylorSwimmingSheetMDP()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rl_config = GRPO_CONFIGS.get(config.rl_algorithm, {"lr": 1e-3, "episodes": 50})
    rl_config["episodes"] = config.rl_episodes
    adapter_path = config.best_sft_adapter
    model = None
    tokenizer = None
    if adapter_path and os.path.exists(adapter_path):
        try:
            os.environ['HF_HUB_OFFLINE'] = '1'
            quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                              bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
            base = AutoModelForCausalLM.from_pretrained("model_cache",
                quantization_config=quant_config, device_map="auto", torch_dtype=torch.bfloat16,
                local_files_only=True, trust_remote_code=True)
            model = PeftModel.from_pretrained(base, adapter_path)
            tokenizer = AutoTokenizer.from_pretrained("model_cache", trust_remote_code=True)
        except Exception as e:
            print(f"Could not load adapter: {e}")
    metrics = train_rl_algorithm(env, model, tokenizer, config.rl_algorithm, rl_config, device)
    return {**metrics, "algorithm": config.rl_algorithm}

def run_full_experiment(config: ExperimentConfig) -> Dict[str, Any]:
    try:
        if config.phase == "sft":
            return run_sft_experiment(config)
        elif config.phase == "rl":
            return run_rl_experiment(config)
    except Exception as e:
        print(f"Experiment failed: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e), "crash": True}

def get_primary_metric(metrics: Dict[str, Any]) -> float:
    if "crash" in metrics and metrics["crash"]:
        return 0.0
    if "mdp_accuracy" in metrics:
        return metrics["mdp_accuracy"]
    if "avg_reward" in metrics:
        return metrics["avg_reward"]
    if "training_loss" in metrics:
        return -metrics["training_loss"]
    return 0.0

def write_jsonl_atomic(entry: dict, jsonl_path: str = "autoresearch.jsonl"):
    temp = f"{jsonl_path}.tmp.{os.getpid()}"
    with open(jsonl_path, "r") as fin:
        lines = fin.readlines()
    with open(temp, "w") as fout:
        fout.writelines(lines)
        fout.write(json.dumps(entry) + "\n")
    os.replace(temp, jsonl_path)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["dataset", "sft", "rl", "full"], default="dataset")
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--algorithm", type=str, default="")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--best-sft", type=str, default="")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.phase == "dataset":
        generate_dataset(args.data_dir)
        return
    if args.phase == "sft":
        if args.variant < len(SFT_VARIATIONS):
            config = SFT_VARIATIONS[args.variant]
            config.num_epochs = args.epochs
            metrics = run_full_experiment(config)
            print(f"METRIC mdp_accuracy={get_primary_metric(metrics)}")
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    print(f"METRIC {k}={v}")
        else:
            print(f"Invalid SFT variant: {args.variant}")
    elif args.phase == "rl":
        if args.algorithm:
            config = ExperimentConfig(phase="rl", rl_algorithm=args.algorithm,
                                      best_sft_adapter=args.best_sft,
                                      rl_episodes=args.episodes)
            metrics = run_full_experiment(config)
            print(f"METRIC avg_reward={get_primary_metric(metrics)}")
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    print(f"METRIC {k}={v}")
    elif args.phase == "full":
        generate_dataset(args.data_dir)
        best_acc = -float('inf')
        best_adapter = ""
        for i, config in enumerate(SFT_VARIATIONS):
            config.num_epochs = args.epochs
            print(f"\n{'='*60}")
            print(f"SFT Variant {i+1}/5: {config.description}")
            print(f"{'='*60}")
            metrics = run_full_experiment(config)
            acc = get_primary_metric(metrics)
            print(f"METRIC mdp_accuracy={acc}")
            if acc > best_acc:
                best_acc = acc
                best_adapter = f"outputs/sft_r{config.lora_r}_{'dora' if config.use_dora else 'lora'}_f{config.freeze_layers}/final_adapter"
        if best_adapter and os.path.exists(best_adapter):
            for algo in RL_ALGORITHMS:
                config = ExperimentConfig(phase="rl", rl_algorithm=algo,
                                          best_sft_adapter=best_adapter,
                                          rl_episodes=args.episodes)
                print(f"\n{'='*60}")
                print(f"RL Algorithm: {algo}")
                print(f"{'='*60}")
                metrics = run_full_experiment(config)
                print(f"METRIC avg_reward={get_primary_metric(metrics)}")

if __name__ == "__main__":
    main()
