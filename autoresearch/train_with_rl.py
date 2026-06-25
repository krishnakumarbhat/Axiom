import os
import argparse
import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, ORPOTrainer, ORPOConfig

# ---------------------------------------------------------------------------
# Setup & Helper Functions
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser(description="Axiom: SFT and RL/ORPO Fine-Tuning Pipeline")
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="Qwen/Qwen2.5-Math-1.5B", 
        help="HF repository name of the pre-trained base model"
    )
    parser.add_argument(
        "--phase", 
        type=str, 
        choices=["sft", "orpo", "both"], 
        default="both",
        help="Which training phase to run (sft, orpo, or both)"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="./results", 
        help="Directory to save checkpoint models"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=1, 
        help="Number of epochs to train"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=1, 
        help="Batch size per device (use 1 for 4GB VRAM)"
    )
    parser.add_argument(
        "--grad_accum", 
        type=int, 
        default=8, 
        help="Gradient accumulation steps to simulate larger batch size"
    )
    return parser.parse_args()


def load_quantized_model_and_tokenizer(model_name: str):
    """Loads model with 4-bit quantization (QLoRA) to fit under 4GB VRAM constraints."""
    print(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    print(f"Loading base model {model_name} in 4-bit (NF4) quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Enable gradient checkpointing and prepare model for kbit training
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    
    return model, tokenizer


def get_lora_config():
    """LoRA configuration for parameter-efficient fine-tuning."""
    return LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )


# ---------------------------------------------------------------------------
# SFT (Supervised Fine-Tuning / Transfer Learning) Phase
# ---------------------------------------------------------------------------

def run_sft(model_name: str, output_dir: str, epochs: int, batch_size: int, grad_accum: int):
    print("\n" + "="*50)
    print("PHASE 1: Supervised Fine-Tuning (SFT)")
    print("="*50)
    
    model, tokenizer = load_quantized_model_and_tokenizer(model_name)
    lora_config = get_lora_config()
    
    # Load dataset (using GSM8k or Math500 / custom dataset stubs for demonstration)
    try:
        print("Loading SFT dataset (GSM8K)...")
        raw_dataset = load_dataset("openai/gsm8k", "main", split="train[:1000]") # small subset for demo
    except Exception as e:
        print(f"Error loading remote dataset: {e}. Falling back to a synthetic local dataset.")
        # Fallback to local dataset to prevent crash without internet
        raw_dataset = Dataset.from_list([
            {
                "question": "A student solves 2 problems on Monday and 3 more on Tuesday. How many problems total?",
                "answer": "Monday: 2, Tuesday: 3. Total: 2 + 3 = 5. \nFinal answer: \\boxed{5}"
            }
        ] * 100)
    
    # Format the dataset for math SFT
    def format_prompts(example):
        texts = []
        for q, a in zip(example['question'], example['answer']):
            # Wrap reasoning step template
            text = (
                f"<|im_start|>system\nYou are a mathematical reasoner. Solve step-by-step and end with \\boxed{{"
                f"answer}}.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>"
            )
            texts.append(text)
        return {"text": texts}
        
    formatted_dataset = raw_dataset.map(format_prompts, batched=True)
    
    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "sft_checkpoints"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        warmup_ratio=0.1,
        max_steps=500,  # limit steps for VRAM limits and quick execution
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_strategy="steps",
        save_steps=200,
        optim="adamw_bnb_8bit", # 8-bit Adam for VRAM efficiency
        report_to="none",
    )
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=formatted_dataset,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=1024,
        tokenizer=tokenizer,
        args=training_args,
    )
    
    print("Starting SFT training...")
    trainer.train()
    
    # Save active LoRA adapter
    sft_adapter_path = os.path.join(output_dir, "sft_adapter")
    trainer.model.save_pretrained(sft_adapter_path)
    tokenizer.save_pretrained(sft_adapter_path)
    print(f"SFT adapter saved to {sft_adapter_path}")
    
    # Clean up to free VRAM for ORPO
    del model, trainer
    torch.cuda.empty_cache()
    return sft_adapter_path


# ---------------------------------------------------------------------------
# ORPO (Odds Ratio Preference Optimization / RL Alignment) Phase
# ---------------------------------------------------------------------------

def run_orpo(base_model_name: str, adapter_path: str | None, output_dir: str, epochs: int, batch_size: int, grad_accum: int):
    print("\n" + "="*50)
    print("PHASE 2: Odds Ratio Preference Optimization (ORPO)")
    print("="*50)
    
    # Use SFT adapter if available, otherwise fall back to base model
    model_to_load = adapter_path if adapter_path is not None else base_model_name
    model, tokenizer = load_quantized_model_and_tokenizer(model_to_load)
    
    # Load ORPO preferred/rejected dataset
    try:
        print("Loading preference dataset...")
        # In practice, this would load a preference dataset like 'Intel/orca_dpo_pairs' or your local mined pairs
        # For demo, we'll create a synthetic local dataset of chosen/rejected math reasoning chains
        raw_dataset = Dataset.from_list([
            {
                "prompt": "Solve: If x = 7, what is x + 5?",
                "chosen": "<think>Substitute 7 into x. x + 5 becomes 7 + 5. 7 + 5 = 12.</think>\nFinal answer: \\boxed{12}",
                "rejected": "<think>Add 7 and 5, which is 13.</think>\nFinal answer: \\boxed{13}"
            }
        ] * 100)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
        
    def format_orpo_pairs(example):
        # ORPO expects a specific format of prompt, chosen, rejected
        prompts = []
        chosens = []
        rejecteds = []
        for p, c, r in zip(example['prompt'], example['chosen'], example['rejected']):
            prompt_str = f"<|im_start|>system\nYou are a mathematical reasoner. Put reasoning inside <think> and </think>.<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
            prompts.append(prompt_str)
            chosens.append(c + "<|im_end|>")
            rejecteds.append(r + "<|im_end|>")
        return {
            "prompt": prompts,
            "chosen": chosens,
            "rejected": rejecteds,
        }
        
    formatted_dataset = raw_dataset.map(format_orpo_pairs, batched=True)
    
    orpo_args = ORPOConfig(
        output_dir=os.path.join(output_dir, "orpo_checkpoints"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=5e-5,
        beta=0.1,  # Weight of the relative odds ratio loss term
        max_steps=300,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_strategy="steps",
        save_steps=150,
        optim="adamw_bnb_8bit",
        max_prompt_length=256,
        max_length=1024,
        report_to="none",
    )
    
    # Using LoRA configuration directly with ORPOTrainer
    lora_config = get_lora_config()
    
    trainer = ORPOTrainer(
        model=model,
        args=orpo_args,
        train_dataset=formatted_dataset,
        peft_config=lora_config,
        tokenizer=tokenizer,
    )
    
    print("Starting ORPO training...")
    trainer.train()
    
    # Save final aligned model (LoRA adapter)
    final_model_path = os.path.join(output_dir, "final_aligned_model")
    trainer.model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"Final aligned model adapter saved to {final_model_path}")
    
    del model, trainer
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    args = get_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    sft_adapter = None
    if args.phase in ["sft", "both"]:
        sft_adapter = run_sft(
            model_name=args.model_name,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum
        )
        
    if args.phase in ["orpo", "both"]:
        # If we didn't run SFT this session, check if there's an existing SFT adapter to load
        if sft_adapter is None:
            potential_sft = os.path.join(args.output_dir, "sft_adapter")
            if os.path.exists(potential_sft):
                sft_adapter = potential_sft
                print(f"Found existing SFT adapter at {sft_adapter}, loading it for ORPO.")
                
        run_orpo(
            base_model_name=args.model_name,
            adapter_path=sft_adapter,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum
        )

if __name__ == "__main__":
    main()
