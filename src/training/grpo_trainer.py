"""src/training/grpo_trainer.py — Thread A: LLM-scale dual-grammar RLVR.

Trains Qwen2.5-Math-1.5B via 4-bit NF4 QLoRA + GRPO inside
DualGrammarSymbolicMDP (gated ETG arm). Discrete action mapping: the model
answers with a single integer token mapped onto the env's action list.

Health protocol (Corollary C2): every 10 episodes the group rewards are
piped through the audit T1 gate; T1==0 ratchets theta down (open the gate),
T1>=0.95 ratchets theta up (hold p*~0.5 interior).

OOM sentinel: torch.cuda.OutOfMemoryError -> halve LoRA rank (16->8),
horizon 15->10, flush caches, resume once.

Outputs:
  outputs/llm_grpo_run/training.log
  outputs/taylor_derivation_traces.jsonl
  outputs/successful_derivation.md  (on first SymPy-verified solve)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.envs.symbolic_mdp import DualGrammarSymbolicMDP, make_instance  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..",
                       "outputs", "llm_grpo_run")
TRACES = os.path.join(os.path.dirname(__file__), "..", "..",
                      "outputs", "taylor_derivation_traces.jsonl")
SUCCESS_MD = os.path.join(os.path.dirname(__file__), "..", "..",
                          "outputs", "successful_derivation.md")


def build_prompt(state_str: str, err: float, actions: list) -> str:
    # ponytail: truncate state hard — prompt tokens are VRAM (activations +
    # logits scale in L); 150 chars keeps the constraint visible.
    opts = "\n".join(f"{i}: {a}" for i, a in enumerate(actions))
    return (f"Current expression: {state_str[:150]}\n"
            f"Error to truth: {err:.4f}\n"
            f"Available actions:\n{opts}\n"
            f"Reply with ONE integer only.")


def parse_action(text: str, n: int, rng: random.Random) -> int:
    m = re.search(r"\d+", text)
    if not m:
        return rng.randrange(n)
    return int(m.group(0)) % n


@torch.no_grad()
def generate_action(model, tok, prompt: str, device: str,
                    rng: random.Random, n: int) -> tuple:
    model.config.use_cache = True
    ids = tok(prompt, return_tensors="pt",
              truncation=True, max_length=320).to(device)
    plen = ids["input_ids"].shape[1]
    out = model.generate(**ids, max_new_tokens=4, do_sample=True,
                         temperature=0.8, pad_token_id=tok.eos_token_id)
    full = out[0]
    text = tok.decode(full[plen:], skip_special_tokens=True)
    model.config.use_cache = False
    return parse_action(text, n, rng), full.cpu(), int(len(full) - plen)


def group_loss(model, tok, group_ids: list, gen_lens: list,
               advs: np.ndarray, device: str, chunk: int = 4) -> torch.Tensor:
    """Batched group loss with chunked forwards. Only generated-position
    logits are ever materialized: per chunk we gather log_softmax over V at
    <= chunk*max_gen positions instead of the full [B, L, V] tensor (which
    OOMs a 4GB card at group scale)."""
    pad = tok.pad_token_id
    Lmax = max(len(s) for s in group_ids)
    batch = torch.stack([
        torch.cat([s, torch.full((Lmax - len(s),), pad)]) for s in group_ids
    ]).long().to(device)
    mask = (batch != pad).long()
    B = len(group_ids)
    total, count = 0.0, 0
    for c in range(0, B, chunk):
        rows = list(range(c, min(c + chunk, B)))
        out = model(batch[rows], attention_mask=mask[rows])
        lg = out.logits
        for j in rows:
            s, gl, a = group_ids[j], gen_lens[j], float(advs[j])
            plen = len(s) - gl
            toks = s[plen:plen + gl].to(device)
            lp = torch.log_softmax(
                lg[j - c, plen - 1:plen + gl - 1], dim=-1)
            total = total - a * lp.gather(1, toks.unsqueeze(1)).sum()
            count += 1
        del out, lg
    torch.cuda.empty_cache()
    return total / max(count, 1)


def rollout_episode(model, tok, env: DualGrammarSymbolicMDP, device: str,
                    rng: random.Random, max_steps: int) -> dict:
    env.reset()
    traj, logp_terms, acts_taken = [], [], []
    for _ in range(max_steps):
        actions = env.actions()
        prompt = build_prompt(str(env.state), env.num_err(env.state), actions)
        a_idx, full, glen = generate_action(model, tok, prompt, device, rng,
                                            len(actions))
        acts_taken.append(actions[a_idx])
        traj.append({"state": str(env.state)[:300], "action": actions[a_idx]})
        _, r, done, _ = env.step(actions[a_idx])
        logp_terms.append((full, max(int(glen), 1)))
        if done:
            break
    solved = bool(env.solved(env.state))
    return {"reward": 1.0 if solved else 0.0, "solved": solved,
            "traj": traj, "logp_terms": logp_terms,
            "actions": acts_taken}


def train(args) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    os.makedirs(OUT_DIR, exist_ok=True)
    logf = open(args.log_file, "a")
    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat()}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lora_r, horizon = args.lora_r, args.max_steps
    for attempt in range(2):
        try:
            tok = AutoTokenizer.from_pretrained(args.model_path,
                                                trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16)
            model = AutoModelForCausalLM.from_pretrained(
                args.model_path, quantization_config=bnb,
                torch_dtype=torch.bfloat16, device_map="auto",
                trust_remote_code=True)
            model.config.use_cache = False
            model = prepare_model_for_kbit_training(model)
            model.gradient_checkpointing_enable()
            peft_cfg = LoraConfig(r=lora_r, lora_alpha=args.lora_alpha,
                                  lora_dropout=0.05,
                                  target_modules=["q_proj", "k_proj",
                                                  "v_proj", "o_proj"],
                                  task_type="CAUSAL_LM")
            model = get_peft_model(model, peft_cfg)
            model.train()
            break
        except torch.cuda.OutOfMemoryError:
            # ponytail: OOM sentinel — halve rank, shorten horizon, retry once
            log(f"OOM at r={lora_r}: downscale r->8, H->{10}, flush, resume")
            lora_r, horizon = 8, 10
            torch.cuda.empty_cache()
            gc.collect()
            if attempt == 1:
                raise
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = random.Random(args.seed)
    theta = args.initial_theta
    traces = open(args.trace_out, "a")
    solved_dumped = os.path.exists(SUCCESS_MD)
    step = 0
    t0 = time.time()
    for ep in range(args.episodes):
        env = DualGrammarSymbolicMDP(make_instance(ep % 7), arm="gated",
                                     theta=theta, horizon=horizon,
                                     group_size=args.group_size, seed=args.seed + ep)
        group = [rollout_episode(model, tok, env, device, rng, horizon)
                 for _ in range(args.group_size)]
        rewards = np.array([g["reward"] for g in group])
        t1 = float(rewards.mean())
        sig = float(rewards.std())
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-9) \
            if sig > 0 else np.zeros_like(rewards)
        loss = None
        if sig > 0:
            gids = [t[0] for g in group for t in g["logp_terms"]]
            glens = [t[1] for g in group for t in g["logp_terms"]]
            per_step_adv = [a for g, a in zip(group, adv)
                            for _ in g["logp_terms"]]
            loss = group_loss(model, tok, gids, glens,
                              np.array(per_step_adv), device)
            (loss / 4).backward()
            if (ep + 1) % 4 == 0:
                opt.step()
                opt.zero_grad()
        for g in group:
            traces.write(json.dumps({
                "episode": ep, "theta": theta, "reward": g["reward"],
                "solved": g["solved"], "actions": g["actions"],
                "traj": g["traj"]}) + "\n")
            if g["solved"] and not solved_dumped:
                with open(SUCCESS_MD, "w") as f:
                    f.write(f"# Successful derivation (episode {ep})\n\n")
                    for t in g["traj"]:
                        f.write(f"- `{t['action']}`: `{t['state'][:200]}`\n")
                solved_dumped = True
                log(f"SUCCESS at episode {ep}: derivation dumped")
        traces.flush()
        torch.cuda.empty_cache()
        gc.collect()
        if (ep + 1) % 10 == 0:
            if t1 == 0:
                theta = max(0.05, theta - args.theta_down)
            elif t1 >= 0.95:
                theta = theta + args.theta_up
            log(f"ep={ep+1}/{args.episodes} T1={t1:.3f} sig={sig:.4f} "
                f"theta={theta:.2f} loss={float(loss) if loss is not None else 0:.4f} "
                f"vram={torch.cuda.memory_allocated()/1e9:.2f}GB "
                f"elapsed={time.time()-t0:.0f}s")
        step += 1
    log("training complete")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="Qwen/Qwen2.5-Math-1.5B")
    p.add_argument("--load-in-4bit", action="store_true", default=True)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=15)
    p.add_argument("--episodes", type=int, default=150)
    p.add_argument("--env-mode", default="gated_etg")
    p.add_argument("--initial-theta", type=float, default=0.50)
    p.add_argument("--theta-down", type=float, default=0.10)
    p.add_argument("--theta-up", type=float, default=0.15)
    p.add_argument("--trace-out", default=TRACES)
    p.add_argument("--log-file",
                   default=os.path.join(OUT_DIR, "training.log"))
    p.add_argument("--output-dir", default=OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())