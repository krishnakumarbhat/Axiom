import os
import json
import time
import torch
import gc
import psutil
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel
)
from datasets import load_dataset
import bitsandbytes as bnb

class QLoRATrainer:

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-Math-1.5B",
        local_weights: Optional[str] = "model.safetensors",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        use_dora: bool = False,
        target_modules: Optional[list] = None,
        freeze_layers: int = 0,
        freeze_embeddings: bool = False,
        output_dir: str = "outputs",
        batch_size: int = 1,
        grad_accum: int = 4,
        max_seq_length: int = 512,
        learning_rate: float = 2e-4,
        num_epochs: int = 3,
        max_steps: int = -1,
        warmup_ratio: float = 0.03,
    ):
        self.model_path = model_path
        self.local_weights = local_weights
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.use_dora = use_dora
        self.target_modules = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        self.freeze_layers = freeze_layers
        self.freeze_embeddings = freeze_embeddings
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.max_seq_length = max_seq_length
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.max_steps = max_steps
        self.warmup_ratio = warmup_ratio
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def setup_model(self):
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        print(f"Loading model from {self.model_path}...")
        if self.local_weights and os.path.exists(self.local_weights):
            print(f"Loading from local safetensors: {self.local_weights}")
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                quantization_config=quant_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                quantization_config=quant_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )

        model = prepare_model_for_kbit_training(model)
        model.gradient_checkpointing_enable()

        if self.freeze_embeddings:
            model.model.embed_tokens.requires_grad_(False)

        if self.freeze_layers > 0:
            for i in range(min(self.freeze_layers, len(model.model.layers))):
                model.model.layers[i].requires_grad_(False)

        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=self.use_dora,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        return model

    def get_tokenizer(self):
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            padding_side="right",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def prepare_dataset(self, data_dir: str = "data"):
        import glob
        files = glob.glob(f"{data_dir}/*.jsonl")
        datasets = {}
        for f in files:
            name = Path(f).stem
            datasets[name] = load_dataset("json", data_files=f, split="train")
        return datasets

    def _tokenize(self, examples, tokenizer):
        texts = []
        for prompt, target in zip(examples["prompt"], examples.get("target", [""] * len(examples["prompt"]))):
            texts.append(f"Question: {prompt}\nAnswer: {target}")
        tok = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        tok["labels"] = tok["input_ids"].clone()
        return tok

    def get_vram_usage(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024 / 1024
        return 0.0

    def train(self, data_dir: str = "data") -> Dict[str, Any]:
        start_time = time.time()
        model = self.setup_model()
        tokenizer = self.get_tokenizer()
        datasets = self.prepare_dataset(data_dir)
        train_dataset = datasets.get("train", None)
        val_dataset = datasets.get("val", None)
        if train_dataset is None:
            raise ValueError(f"No train dataset found in {data_dir}")

        train_dataset = train_dataset.map(
            lambda x: self._tokenize(x, tokenizer),
            batched=True,
            remove_columns=train_dataset.column_names,
        )
        if val_dataset is not None:
            val_dataset = val_dataset.map(
                lambda x: self._tokenize(x, tokenizer),
                batched=True,
                remove_columns=val_dataset.column_names,
            )

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            gradient_accumulation_steps=self.grad_accum,
            learning_rate=self.learning_rate,
            warmup_ratio=self.warmup_ratio,
            num_train_epochs=self.num_epochs,
            max_steps=self.max_steps,
            logging_steps=1,
            eval_strategy="steps" if val_dataset is not None else "no",
            eval_steps=10,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
            load_best_model_at_end=True if val_dataset is not None else False,
            fp16=False,
            bf16=True,
            gradient_checkpointing=True,
            optim="paged_adamw_8bit",
            report_to="none",
            ddp_find_unused_parameters=False,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )
        if val_dataset is not None:
            trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=3))

        train_result = trainer.train()
        final_loss = train_result.training_loss if train_result else 0.0
        final_vram = self.get_vram_usage()
        elapsed = time.time() - start_time
        metrics = {
            "training_loss": float(final_loss),
            "vram_mb": final_vram,
            "elapsed_s": elapsed,
            "lora_r": self.lora_r,
            "use_dora": self.use_dora,
            "freeze_layers": self.freeze_layers,
            "freeze_embeddings": self.freeze_embeddings,
        }
        model.save_pretrained(f"{self.output_dir}/final_adapter")
        tokenizer.save_pretrained(f"{self.output_dir}/final_adapter")
        return metrics

    def evaluate_on_mdp(self, model_path: str, n_episodes: int = 10) -> float:
        from src.sympy_mdp_env import TaylorSwimmingSheetMDP
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                          bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
        base = AutoModelForCausalLM.from_pretrained(self.model_path, quantization_config=quant_config,
                                                    device_map="auto", torch_dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, model_path)
        model.eval()
        mdp = TaylorSwimmingSheetMDP()
        successes = 0
        accuracies = []
        for ep in range(n_episodes):
            state = mdp.reset()
            for step in range(mdp.max_steps):
                prompt = f"Current expression: {mdp.state_to_str()}\nChoose operation: {', '.join(mdp.SYMPY_OPS)}\nOperation:"
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=5, do_sample=False)
                pred = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                try:
                    action_idx = mdp.SYMPY_OPS.index(pred)
                except ValueError:
                    action_idx = 0
                _, reward, done, _ = mdp.step(action_idx)
                if reward >= 9.0:
                    successes += 1
                    break
            accuracies.append(float(mdp._compute_error_loss(mdp.state)))
        final_acc = (successes / n_episodes) * 100.0
        return final_acc


def run_experiment(config: Dict[str, Any]) -> Dict[str, Any]:
    print(f"\n{'='*60}")
    print(f"Running experiment with config: {json.dumps(config, indent=2)}")
    print(f"{'='*60}")
    gc.collect()
    torch.cuda.empty_cache()
    trainer = QLoRATrainer(**config)
    train_metrics = trainer.train(data_dir=config.get("data_dir", "data"))
    print(f"Training metrics: {json.dumps(train_metrics, indent=2)}")
    adapter_path = f"{trainer.output_dir}/final_adapter"
    if os.path.exists(adapter_path):
        try:
            mdp_acc = trainer.evaluate_on_mdp(adapter_path, n_episodes=5)
            print(f"MDP evaluation accuracy: {mdp_acc:.2f}%")
            train_metrics["mdp_accuracy"] = mdp_acc
        except Exception as e:
            print(f"MDP evaluation failed: {e}")
            train_metrics["mdp_accuracy"] = 0.0
    else:
        train_metrics["mdp_accuracy"] = 0.0
    print(f"Final metrics: {json.dumps(train_metrics, indent=2)}")
    return train_metrics
