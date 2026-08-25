import os
import argparse
import re
import torch
import sympy
from sympy.parsing.sympy_parser import parse_expr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ---------------------------------------------------------------------------
# Answer Extraction & Math Verification Helpers
# ---------------------------------------------------------------------------

def extract_answer(text: str) -> str:
    """Extracts the mathematical answer from a string, prioritizing \\boxed{} content."""
    start = text.rfind("\\boxed{")
    if start < 0:
        # Fallback to last math span or numbers
        matches = re.findall(r"\$(.+?)\$", text, flags=re.DOTALL)
        if matches:
            return matches[-1].strip()
        numeric_matches = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", text)
        if numeric_matches:
            return numeric_matches[-1].strip()
        return text.strip()
    
    cursor = start + len("\\boxed{")
    depth = 1
    chars = []
    while cursor < len(text) and depth > 0:
        char = text[cursor]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                break
        if depth > 0:
            chars.append(char)
        cursor += 1
    return "".join(chars).strip() if chars else text.strip()


def normalize_answer(text: str) -> str:
    """Normalizes formatting for symbolic math comparison."""
    cleaned = text.strip()
    cleaned = cleaned.replace("\n", " ")
    cleaned = cleaned.replace("\\left", "")
    cleaned = cleaned.replace("\\right", "")
    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.replace(",", "")
    cleaned = re.sub(r"\s+", "", cleaned)
    return cleaned.rstrip(".")


def _latex_to_expr(text: str) -> str:
    """Converts LaTeX fraction and power constructs to Python expression syntax."""
    expr = text
    expr = expr.replace("^", "**")
    expr = expr.replace("\\cdot", "*")
    expr = expr.replace("\\times", "*")
    expr = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", expr)
    expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", expr)
    expr = expr.replace("{", "(").replace("}", ")")
    return expr


def to_sympy(candidate: str):
    """Parses a normalized latex/string candidate into a sympy expression object."""
    if not candidate:
        raise ValueError("Empty candidate string")
    normalized = normalize_answer(candidate)
    return parse_expr(_latex_to_expr(normalized), evaluate=True)


def is_equivalent(ans1: str, ans2: str) -> bool:
    """Checks if two mathematical answers are algebraically equivalent using SymPy."""
    norm1 = normalize_answer(ans1)
    norm2 = normalize_answer(ans2)
    if norm1 == norm2:
        return True
    try:
        expr1 = to_sympy(norm1)
        expr2 = to_sympy(norm2)
        return sympy.simplify(expr1 - expr2) == 0
    except Exception:
        return False


def vote_best_answer(candidates: list[str]) -> tuple[str, int]:
    """
    Selects the most common answer from candidate generations using SymPy equivalence.
    Returns a tuple of (best_answer, vote_count).
    """
    if not candidates:
        return "", 0
    
    unique_answers = []
    counts = []
    
    for ans in candidates:
        if not ans:
            continue
        found = False
        for i, unique in enumerate(unique_answers):
            if is_equivalent(ans, unique):
                counts[i] += 1
                found = True
                break
        if not found:
            unique_answers.append(ans)
            counts.append(1)
            
    if not unique_answers:
        return "", 0
    
    best_idx = counts.index(max(counts))
    return unique_answers[best_idx], counts[best_idx]


# ---------------------------------------------------------------------------
# Inference Runtime
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Axiom: Quantized Math Model Inference")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-Math-1.5B",
        help="HF repository name of the pre-trained base model"
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Optional path to a trained LoRA adapter directory (e.g. results/final_aligned_model)"
    )
    parser.add_argument(
        "--question",
        type=str,
        default="If x + y = 10 and x - y = 4, what is x * y?",
        help="The math question to solve"
    )
    parser.add_argument(
        "--prompt_format",
        type=str,
        choices=["cot", "think"],
        default="cot",
        help="Formatting style to use ('cot' for standard SFT, 'think' for ORPO reasoning chains)"
    )
    parser.add_argument(
        "--num_generations",
        type=int,
        default=1,
        help="Number of completions to sample for Best-of-N / Self-Consistency"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (set to 0 for greedy decoding)"
    )
    args = parser.parse_args()

    # Load 4-bit model and tokenizer
    print(f"[*] Loading tokenizer for {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[*] Loading base model {args.model_name} (4-bit NF4 quantized for VRAM limits)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load LoRA adapter if specified and exists
    adapter_to_load = None
    if args.adapter_path:
        adapter_to_load = args.adapter_path
    else:
        # Fall back automatically to final_aligned_model or sft_adapter if present in the results folder
        potential_aligned = "./results/final_aligned_model"
        potential_sft = "./results/sft_adapter"
        if os.path.exists(potential_aligned):
            adapter_to_load = potential_aligned
        elif os.path.exists(potential_sft):
            adapter_to_load = potential_sft

    if adapter_to_load and os.path.exists(adapter_to_load):
        print(f"[*] Loading PEFT adapter from {adapter_to_load}...")
        model = PeftModel.from_pretrained(model, adapter_to_load)
    else:
        print("[!] No training adapter loaded. Executing inference directly on the base model.")

    # Format the prompt using the selected template style
    if args.prompt_format == "cot":
        prompt = (
            f"<|im_start|>system\nYou are a mathematical reasoner. Solve step-by-step and end with \\boxed{{answer}}.<|im_end|>\n"
            f"<|im_start|>user\n{args.question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:  # think (ORPO / R1 style)
        prompt = (
            f"<|im_start|>system\nYou are a mathematical reasoner. Put reasoning inside <think> and </think>.<|im_end|>\n"
            f"<|im_start|>user\n{args.question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    print(f"\n[*] Question: {args.question}")
    print(f"[*] Generating {args.num_generations} candidate answer(s) (temp={args.temperature})...\n")

    completions = []
    extracted_answers = []

    # Configure generation parameters
    gen_kwargs = {
        "max_new_tokens": 1024,
        "do_sample": args.temperature > 0,
        "temperature": args.temperature if args.temperature > 0 else None,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if args.temperature == 0:
        gen_kwargs["num_beams"] = 1

    for idx in range(args.num_generations):
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        
        # Decode only the generated assistant tokens
        generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
        completion = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        completions.append(completion)
        
        # Extract response answer
        ans = extract_answer(completion)
        extracted_answers.append(ans)
        
        print(f"--- Completion {idx + 1} ---")
        print(completion)
        print(f"--> Extracted Answer: \\boxed{{{ans}}}\n")

    # If we have multiple completions, perform Self-Consistency voting using symbolic math checks
    if args.num_generations > 1:
        best_answer, votes = vote_best_answer(extracted_answers)
        print("=" * 60)
        print("Self-Consistency Consensus (Best-of-N):")
        print(f"Voted Best Answer: \\boxed{{{best_answer}}}")
        print(f"Consensus Confidence: {votes}/{args.num_generations} votes")
        print("=" * 60)
    else:
        print("=" * 60)
        print(f"Final Answer: \\boxed{{{extracted_answers[0]}}}")
        print("=" * 60)


if __name__ == "__main__":
    main()
