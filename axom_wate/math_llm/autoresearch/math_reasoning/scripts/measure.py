"""Measure Qwen2.5-Math-1.5B for real on GSM8K and MATH-500, scored with this project's own scorer.

Greedy answers first, then majority voting over 8 samples ("best_of_n_search").
Two prompts: "examples" shows four solved problems, which suits a base model. "chat" only gives the
instruction; the base model then often repeats the question.
Usage: python measure.py <gsm8k|math500> <output folder> <minutes> <examples|chat> [scorer folder]
"""

from __future__ import annotations

import json
import signal
import sys
import time
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Math-1.5B"
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
VOTES = 8
EXAMPLES = r"""Problem: A box holds 12 pens. Mia buys 3 boxes and gives away 7 pens. How many pens does she have left?
Solution: Three boxes hold 3 * 12 = 36 pens. After giving away 7 pens she has 36 - 7 = 29 pens. The final answer is \boxed{29}.

Problem: Solve $2x + 3 = 11$ for $x$.
Solution: Subtracting 3 from both sides gives $2x = 8$, so $x = 4$. The final answer is \boxed{4}.

Problem: A shirt costs $40. It is sold with a discount of 25%, and then a tax of 10% is added. What is the final price in dollars?
Solution: The discount is 0.25 * 40 = 10 dollars, so the price is 30 dollars. The tax is 0.10 * 30 = 3 dollars. The final price is 30 + 3 = 33 dollars. The final answer is \boxed{33}.

Problem: What is the probability that two fair dice show the sum 4?
Solution: There are 36 equally likely results. The sum 4 comes from (1,3), (2,2) and (3,1), so there are 3 of them. The probability is $\frac{3}{36} = \frac{1}{12}$. The final answer is \boxed{\frac{1}{12}}.

"""


def load_cases(name: str) -> list[dict[str, str]]:
    """The first questions of the public test set, in the original order."""
    from datasets import load_dataset

    if name == "gsm8k":
        rows = load_dataset("openai/gsm8k", "main", split="test").select(range(400))
        return [{"question": r["question"], "gold": r["answer"].split("####")[-1].strip()} for r in rows]
    rows = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [{"question": r["problem"], "gold": r["answer"]} for r in rows]


def majority(answers: list[str]) -> str:
    """The most frequent answer; the first one wins a tie."""
    return Counter(answers).most_common(1)[0][0]


def equal_with_limit(scorer, answer: str, gold: str, seconds: int = 5) -> bool:
    """Symbolic comparison that gives up after some seconds (counts as wrong)."""

    def stop(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        return bool(scorer.is_symbolically_equivalent(answer, gold))
    except Exception:  # a broken formula or the time limit
        return False
    finally:
        signal.alarm(0)


def box_closed(text: str) -> bool:
    """True if a \\boxed{...} in the text is complete; braces inside it, as in \\frac{1}{2}, are counted."""
    for part in text.split("\\boxed{")[1:]:
        depth = 1
        for char in part:
            depth += (char == "{") - (char == "}")
            if depth == 0:
                return True
    return False


class BoxClosed:
    """Stops each sequence after its boxed answer is complete."""

    def __init__(self, tokenizer, prompt_length: int):
        self.tokenizer, self.start, self.done, self.step = tokenizer, prompt_length, None, 0

    def __call__(self, ids, scores, **kwargs):
        import torch

        if self.done is None:
            self.done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        self.step += 1
        if self.step % 8 == 0:
            tail = self.tokenizer.batch_decode(ids[:, max(self.start, ids.shape[1] - 64):])
            self.done |= torch.tensor([box_closed(t) for t in tail], device=ids.device)
        return self.done


def build_prompts(tokenizer, questions: list[str], style: str) -> list[str]:
    """The text that the model has to continue."""
    if style == "examples":
        return [f"{EXAMPLES}Problem: {q}\nSolution:" for q in questions]
    chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}] for q in questions]
    return [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]


def generate(model, tokenizer, prompts: list[str], samples: int, limit: int = 768) -> list[list[str]]:
    import torch
    from transformers import StoppingCriteriaList

    batch = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    start = batch["input_ids"].shape[1]
    how = {"do_sample": False} if samples == 1 else {"do_sample": True, "temperature": 0.7, "top_p": 0.95, "num_return_sequences": samples}
    with torch.inference_mode():
        out = model.generate(**batch, max_new_tokens=limit, pad_token_id=tokenizer.pad_token_id,
                             stopping_criteria=StoppingCriteriaList([BoxClosed(tokenizer, start)]), **how)
    texts = tokenizer.batch_decode(out[:, start:], skip_special_tokens=True)
    return [texts[i * samples:(i + 1) * samples] for i in range(len(prompts))]


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, folder, minutes, style = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    sys.path.insert(0, sys.argv[5] if len(sys.argv) > 5 else str(Path(__file__).parents[1] / "src/math_autoresearch"))
    import evaluation as scorer

    end = time.time() + 60 * minutes
    cases = load_cases(name)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    torch.manual_seed(0)
    folder.mkdir(parents=True, exist_ok=True)
    for method, samples, size, count in (("greedy", 1, 40, len(cases)), ("vote8", VOTES, 8, 200)):
        torch.cuda.reset_peak_memory_stats()
        with (folder / f"{name}_{style}_{method}.jsonl").open("w", encoding="utf-8") as sink:
            for i in range(0, min(count, len(cases)), size):
                if time.time() > end:
                    break
                part, begin = cases[i:i + size], time.time()
                answers = generate(model, tokenizer, build_prompts(tokenizer, [c["question"] for c in part], style), samples)
                spent = (time.time() - begin) / len(part)
                for case, texts in zip(part, answers):
                    found = [scorer.normalize_answer(scorer.extract_answer(t)) for t in texts]
                    final = majority(found)
                    row = {"question": case["question"], "gold": case["gold"], "answers": found, "final": final,
                           "boxed": sum("\\boxed{" in t for t in texts) / len(texts),
                           "exact": final == scorer.normalize_answer(case["gold"]),
                           "equal": equal_with_limit(scorer, final, case["gold"]),
                           "seconds": round(spent, 3), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
                    if samples == 1:
                        row["text"] = texts[0]
                    sink.write(json.dumps(row) + "\n")
                sink.flush()
                print(name, style, method, i + len(part), flush=True)


if __name__ == "__main__":
    main()
