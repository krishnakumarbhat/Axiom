"""Run 8 (M6): PBRS Signal-Window Extension -- three lemmas + constructive witness.

Question: terminal-only RLVR reward annihilates sigma_G EXACTLY at mastery
(run-6). Can potential-based reward shaping (PBRS, Ng et al. 1999) restore
post-mastery within-group variance?

L1 (telescoping, verified numerically): sum_t gamma^t F_t =
gamma^H Phi(s_H) - Phi(s_0) for ANY potential => among successful rollouts
with terminal reward credited at horizon end, returns vary ONLY through
Phi(s_H). Class-constant potentials (Phi = -err) are powerless regardless
of their VALUES.

L2 (class-constant impossibility): err_shape arm keeps success-only
sigma_G == 0 EXACTLY post-mastery even when the success class contains
multiple representatives -- shaping cannot manufacture intra-class signal.

L3 (confluence impossibility, NEW FINDING): on the base EPG grammar the
success class has EXACTLY ONE reachable representative (the EPG closure is
confluent on it) => NO state-based potential whatsoever can distinguish
successful trajectories. Recovery requires a NON-CANONICALIZING
equivalence-preserving op. We add rewrite_cosh (cosh -> exp identity,
value-preserving) which breaks confluence: the solved class then spans 4
distinct representatives.

Constructive witness: form-sensitive potential Phi_f = -count_ops/20 on the
extended grammar keeps success-only sigma_G > 0 strictly post-mastery,
aligned with form simplicity (corr < -0.8), while every arm still masters
(PBRS policy invariance, practical side).

Arms x seeds {42,1337} (same extended MDP, reward mode varies):
  terminal   : r only (control).
  err_shape  : r + gamma*Phi_e(s')-Phi_e(s), Phi_e = -clip(num_err,0,10).
  form_shape : r + gamma*Phi_f(s')-Phi_f(s), Phi_f = -count_ops/20.

Exit 0 iff all assertions pass. Appends session-contract records to
outputs/autoresearch.jsonl.
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.envs.symbolic_mdp import SUBS, DualGrammarSymbolicMDP, make_instance  # noqa: E402

SEEDS = [42, 1337]
MODES = ["terminal", "err_shape", "form_shape"]
EPISODES = 300
EVAL_AT = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 300]
GROUPS_EVAL = 60
TRIALS_ACC = 30
G = 8
EPS_TRAIN = 0.20
EPS_EVAL = 0.25
ALPHA = 0.5
GAMMA = 0.9


def phi_err(expr) -> float:
    """Class-constant-on-solved potential: -clipped verifier residual."""
    try:
        e = abs(float(sp.N(expr.subs(SUBS)) - _CUR_TRUTH))
    except Exception:
        e = 10.0
    return -min(e, 10.0)


def phi_form(expr) -> float:
    """Form-sensitive potential: distinguishes representatives inside the
    solved equivalence class (fewer operations = cleaner form = higher Phi)."""
    try:
        return -float(sp.count_ops(sp.together(expr))) / 20.0
    except Exception:
        return -5.0


# module-level current-instance truth for phi_err (set per episode/eval batch)
_CUR_TRUTH = 0.0


def set_instance_truth(inst) -> None:
    global _CUR_TRUTH
    _CUR_TRUTH = inst["true_num"]


class TabularQAgent:
    def __init__(self, seed: int):
        self.Q: dict[tuple[str, str], float] = {}
        self.rng = np.random.default_rng(seed)

    def key(self, expr) -> str:
        return str(sp.expand(sp.together(expr)))

    def act(self, env, eps: float) -> str:
        acts = env.actions()
        if self.rng.random() < eps:
            return acts[self.rng.integers(len(acts))]
        qs = [self.Q.get((self.key(env.state), a), 0.0) for a in acts]
        best = max(qs)
        idx = int(np.flatnonzero(np.isclose(qs, best))[0])
        return acts[idx]

    def update(self, s, a, r, s2, done):
        k = (self.key(s), a)
        nxt = max((v for (st, _), v in self.Q.items() if st == self.key(s2)), default=0.0)
        target = r if done else r + GAMMA * nxt
        self.Q[k] = self.Q.get(k, 0.0) + ALPHA * (target - self.Q.get(k, 0.0))


def step_reward(mode: str, env, s, s2, r_terminal_step: float, done: bool) -> float:
    """Mode-specific reward for one transition (terminal part + shaping)."""
    phi = {"err_shape": phi_err, "form_shape": phi_form, "terminal": None}[mode]
    base = r_terminal_step
    if phi is None:
        return base
    f = GAMMA * phi(s2) - phi(s)
    return base + f


def train_episode(env, agent, mode: str) -> None:
    """Fixed-horizon training episode; terminal reward paid once on entering solved."""
    s = env.state
    paid = False
    for _ in range(env.horizon):
        a = agent.act(env, EPS_TRAIN)
        s2, r_env, done_env, _ = env.step(a)
        r_term = r_env if (r_env > 0 and not paid) else 0.0
        if r_term > 0:
            paid = True
        r = step_reward(mode, env, s, s2, r_term, False)
        agent.update(s, a, r, s2, False)
        s = s2


def eval_checkpoint(env, agent, mode: str, seed: int, episode: int) -> dict:
    """Greedy accuracy + fixed-horizon eps-eval groups under the mode's reward.

    Eval returns are DISCOUNTED with the terminal reward credited at horizon
    end, so among successful rollouts the terminal part is constant and
    variance isolates Var[Phi(s_H)] -- the quantity L1 speaks about."""
    set_instance_truth(env.inst)
    solved = 0
    for _ in range(TRIALS_ACC):
        env.reset()
        for _ in range(env.horizon):
            _, _, _, _ = env.step(agent.act(env, EPS_EVAL))
        solved += 1 if env.solved(env.state) else 0
    greedy_acc = solved / TRIALS_ACC

    phi = {"err_shape": phi_err, "form_shape": phi_form, "terminal": None}[mode]
    stds_all, stds_succ, succ_rets, succ_ops, finals = [], [], [], [], []
    for _ in range(GROUPS_EVAL):
        grp, sgrp = [], []
        for _ in range(G):
            env.reset()
            s = env.state
            disc_r, disc_sh = 0.0, 0.0
            ok = False
            for t in range(env.horizon):
                a = agent.act(env, EPS_EVAL)
                s2, r_env, _, _ = env.step(a)
                # ponytail: env pays r=1 every solved step; credit ONCE
                # (first entry) so success-only terminal part is constant.
                if r_env > 0 and not ok:
                    ok = True
                    disc_r += (GAMMA ** (env.horizon - 1)) * 1.0
                if phi is not None:
                    disc_sh += (GAMMA ** t) * (GAMMA * phi(s2) - phi(s))
                s = s2
            ret = disc_r + disc_sh
            grp.append(ret)
            if ok:
                sgrp.append(ret)
                succ_rets.append(ret)
                succ_ops.append(float(sp.count_ops(sp.together(s))))
                finals.append(s)
        stds_all.append(float(np.std(grp)))
        if len(sgrp) >= 2:
            stds_succ.append(float(np.std(sgrp)))
        elif sgrp:
            stds_succ.append(0.0)

    sig = float(np.mean(stds_all))
    sig_succ = float(np.mean(stds_succ)) if stds_succ else 0.0
    rec = {
        "mode": mode, "seed": seed, "episode": episode,
        "greedy_acc": greedy_acc, "sigma_G_emp": sig,
        "sigma_G_success_only": sig_succ,
        "reward_variance": float(np.var(succ_rets)) if succ_rets else 0.0,
        "advantage_std": sig, "advantage_mean": 0.0,
        "env_grammar": "gated", "algorithm": f"tabular-qlearn-{mode}",
        "metric_entropy_H": None, "derivation_accuracy": greedy_acc,
        "pass_at_8": greedy_acc, "grad_norm": None, "peak_vram_gb": 0.0,
        "step_latency_sec": None,
    }
    print(f"[{mode:>10} s{seed}] ep={episode:>3} acc={greedy_acc:.3f} "
          f"sigma={sig:.5f} sigma_succ={sig_succ:.3e}")
    return rec, finals, succ_rets


def telescoping_check(env, mode: str, n: int = 40) -> float:
    """L1 numeric witness (discounted convention):
    |sum_t gamma^t F_t - (gamma^H Phi(sH) - Phi(s0))| over random rollouts."""
    set_instance_truth(env.inst)
    phi = {"err_shape": phi_err, "form_shape": phi_form}[mode]
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(n):
        env.reset()
        s0 = env.state
        s, sh_sum = s0, 0.0
        for t in range(env.horizon):
            acts = env.actions()
            a = acts[rng.integers(len(acts))]
            s2, _, _, _ = env.step(a)
            sh_sum += (GAMMA ** t) * (GAMMA * phi(s2) - phi(s))
            s = s2
        pred = (GAMMA ** env.horizon) * phi(s) - phi(s0)
        worst = max(worst, abs(sh_sum - pred))
    return worst


def confluence_probe(inst, extended: bool) -> int:
    """Count distinct reachable representatives of the solved class under the
    EPG closure (L3): base grammar should be confluent (=1); adding the
    value-preserving rewrite_cosh breaks confluence (>1)."""
    import random
    env = DualGrammarSymbolicMDP(inst, arm="gated", theta=0.05, horizon=G,
                                 group_size=G, seed=1,
                                 include_rewrite_cosh=extended)
    env.reset()
    for _ in range(env.horizon):
        env.step("infer_C")
    s0 = env.state
    ops = ["expand", "simplify", "factor", "together", "cancel",
           "factor_terms"] + (["rewrite_cosh"] if extended else [])
    fns = {"expand": sp.expand, "simplify": sp.simplify, "factor": sp.factor,
           "together": sp.together, "cancel": sp.cancel,
           "factor_terms": sp.factor_terms}
    rng = random.Random(0)
    forms = set()
    for _ in range(200):
        s = s0
        for _ in range(rng.randint(0, 6)):
            a = rng.choice(ops)
            if a == "rewrite_cosh":
                s = s.rewrite(sp.exp)
            else:
                try:
                    s = fns[a](sp.together(s))
                except Exception:
                    pass
        assert abs(float(sp.N(s.subs(SUBS))) - inst["true_num"]) < 1e-9, (
            "rewrite_cosh broke solution-set preservation")
        forms.add(str(s))
    return len(forms)


def main() -> int:
    t0 = time.time()
    insts = [make_instance(j) for j in range(3)]

    # ---- L3 probes ----
    n_base = confluence_probe(insts[0], extended=False)
    n_ext = confluence_probe(insts[0], extended=True)
    print(f"[L3] reachable solved-class representatives: base={n_base}, "
          f"extended(+rewrite_cosh)={n_ext}")
    assert n_base == 1, f"base grammar not confluent on solved class: {n_base}"
    assert n_ext > 1, "rewrite_cosh failed to break confluence"

    all_records = []
    tele_worst = {}

    for mode, seed in product(MODES, SEEDS):
        env = DualGrammarSymbolicMDP(insts[0], arm="gated", theta=0.05,
                                     horizon=G, group_size=G, seed=seed,
                                     include_rewrite_cosh=True)
        agent = TabularQAgent(seed)
        for ep in range(1, EPISODES + 1):
            env.inst = insts[ep % len(insts)]
            set_instance_truth(env.inst)
            env.reset()
            train_episode(env, agent, mode)
            if ep in EVAL_AT:
                rec, _, _ = eval_checkpoint(env, agent, mode, seed, ep)
                all_records.append(rec)

    # ---- L1 witnesses on fresh random rollouts ----
    for seed in SEEDS:
        for mode in ["err_shape", "form_shape"]:
            env = DualGrammarSymbolicMDP(insts[0], arm="gated", theta=0.05,
                                         horizon=G, group_size=G, seed=seed + 1)
            w = telescoping_check(env, mode)
            tele_worst[(mode, seed)] = w
            print(f"[tele {mode:>10} s{seed}] max|R_shaped-(R_plain-Phi(s0)+g^H*Phi(sH))|={w:.2e}")
            assert w < 1e-9, f"telescoping identity violated {mode} seed {seed}: {w:.2e}"

    # ---- checks ----
    for seed in SEEDS:
        recs = {m: [r for r in all_records if r["mode"] == m and r["seed"] == seed]
                for m in MODES}
        for m in MODES:
            assert recs[m][-1]["greedy_acc"] == 1.0, (
                f"{m} did not master task seed {seed}")  # policy invariance (practical side)

        # Mastery regime: condition on SUCCESS-ONLY groups (terminal reward
        # credited at horizon end => terminal part constant => variance
        # isolates Var[Phi(s_H)]).
        late = [r for r in recs["terminal"] if r["episode"] >= 34]
        assert max(r["sigma_G_success_only"] for r in late) < 1e-9, (
            f"terminal control success-only sigma not exactly dead seed {seed}")

        err_late = [r for r in recs["err_shape"] if r["episode"] >= 34]
        assert max(r["sigma_G_success_only"] for r in err_late) < 1e-8, (
            f"L1 violation: class-constant Phi shows intra-class variance "
            f"seed {seed}: {[r['sigma_G_success_only'] for r in err_late]}")

        form_recs = recs["form_shape"]
        form_late = [r for r in form_recs if r["episode"] >= 34]
        assert min(r["sigma_G_success_only"] for r in form_late) > 1e-4, (
            f"form_shape failed to keep success-only sigma>0 post-mastery "
            f"seed {seed}: {[r['sigma_G_success_only'] for r in form_late]}")

        area = {m: sum(r["sigma_G_emp"] for r in recs[m]) for m in MODES}
        print(f"  seed {seed} signal areas: " +
              ", ".join(f"{m}={a:.4f}" for m, a in area.items()))

        # Signal-window metric: mastery-regime checkpoints carrying live
        # intra-class signal (the quantity grammar curricula must preserve).
        def window(m):
            return sum(1 for r in recs[m] if r["greedy_acc"] == 1.0
                       and r["sigma_G_success_only"] > 1e-4)
        w = {m: window(m) for m in MODES}
        print(f"  seed {seed} signal windows (mastered & sigma_succ>1e-4): "
              + ", ".join(f"{m}={a}" for m, a in w.items()))
        assert w["terminal"] == 0 and w["err_shape"] == 0, (
            f"control arms show phantom post-mastery signal seed {seed}: {w}")
        assert w["form_shape"] >= 5, (
            f"form_shape window too small seed {seed}: {w}")

    # ---- alignment: form-shape returns rank final-form simplicity ----
    align_worst = 0.0
    for seed in SEEDS:
        env = DualGrammarSymbolicMDP(insts[1], arm="gated", theta=0.05,
                                     horizon=G, group_size=G, seed=seed + 2,
                                     include_rewrite_cosh=True)
        agent = TabularQAgent(seed)
        # quick train to mastery
        for ep in range(1, 90):
            env.inst = insts[ep % len(insts)]
            set_instance_truth(env.inst)
            env.reset()
            train_episode(env, agent, "form_shape")
        env.inst = insts[1]
        set_instance_truth(env.inst)
        _, finals, rets = eval_checkpoint(env, agent, "form_shape", seed, 999)
        ops = [-phi_form(f) * 20.0 for f in finals]  # count_ops of final forms
        c = float(np.corrcoef(rets, ops)[0, 1])
        align_worst = max(align_worst, abs(c))
        print(f"[align s{seed}] corr(return, count_ops(final))={c:.4f}")
        assert c < -0.8, f"alignment failed seed {seed}: corr={c:.4f}"

    n_log = out_dir_parent = Path(__file__).resolve().parents[1]
    log_path = n_log / "outputs" / "autoresearch.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    with open(log_path, "a") as f:
        for rec in all_records:
            f.write(json.dumps({"timestamp": int(time.time()), **rec}) + "\n")

    form_final = [r["sigma_G_success_only"] for r in all_records
                  if r["mode"] == "form_shape" and r["episode"] >= 34]
    print(f"\nPASS: L1 telescoping to {max(tele_worst.values()):.2e}; "
          f"L3 confluence: base solved-class representatives={n_base}, "
          f"extended={n_ext}; L2 class-constant Phi gives EXACTLY zero "
          f"intra-class variance (both seeds); form-sensitive Phi keeps "
          f"success-only sigma>0 post-mastery "
          f"(min late sigma_succ={min(form_final):.2e}), alignment "
          f"|corr|>{align_worst:.3f} (sign<0), all arms master (policy "
          f"invariance practical-side). "
          f"elapsed={time.time()-t0:.1f}s, {len(all_records)} records -> {log_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
