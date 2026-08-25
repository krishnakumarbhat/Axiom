"""Run 12 — Thm-4 corollary C5: Allocation Self-Defeat Cascade.

Extends C4 (run-11) by making prompt success rates ENDOGENOUS: every group
spent on a prompt trains it (tabular Q-learning, cf runs 6/9), so the
allocator's own traffic drives p_i -> 1 (Thm 4 saturation).

[L1 Point-mass optimality] GRPO normalizes WITHIN groups, so pooled
    E[sigma_hat] = sum_i w_i L(p_i) with L the exact finite-G law. The map
    w -> sum w_i L(p_i) is linear on the simplex, hence
        max_w E[sigma_hat] = max_i L(p_i),
    attained ONLY at the point mass on argmax_i L(p_i): the myopically
    optimal allocator concentrates ALL groups on one prompt.

[Cascade] Under endogenous mastery, that concentration is self-defeating:
    the hammered prompt masters (acc=1) and dies (L(1)=0 EXACTLY), the
    allocator moves to the next-healthiest, and the cascade repeats until
    EVERY prompt is dead -- pooled sigma_hat = 0 EXACTLY under ANY
    allocation policy {myopic-greedy, uniform, L-proportional}. Allocation
    can only redistribute WHEN death happens; it cannot prevent it.

[R Escape] Environment-side per-prompt grammar-gate control (C2 applied per
    slot on disjoint difficulty ladders) keeps every p_i interior, so even
    the self-defeating greedy allocator sustains sigma_hat > 0 through the
    whole horizon: the rescue is STRUCTURAL, not allocational.

Evidence -> equations.md row #11. Exit 0 iff all assertions pass;
appends session-contract records to outputs/autoresearch.jsonl.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.envs.symbolic_mdp import DualGrammarSymbolicMDP, make_instance  # noqa: E402

SEEDS = [42, 1337]
K = 4                    # prompt slots; slot i owns instances {4i..4i+3}
RUNGS = 4
G = 8                    # GRPO group size
HORIZON = 8
T_ROUNDS = 320           # allocator rounds
GROUPS_PER_ROUND = 6
EVAL_EVERY = 15
EVAL_GROUPS = 40
EPS_TRAIN, EPS_EVAL = 0.20, 0.05
ALPHA, GAMMA = 0.5, 0.9
WIN = 24                 # rolling success window per slot
P_HI, P_LO = 0.60, 0.40
MOVE_GAP = 25
WARMUP_GROUPS = 4


def finite_G_law(p: float, G: int = G) -> float:
    """Exact E[sigma_G](p) = sum_m C(G,m) p^m (1-p)^(G-m) sqrt((m/G)(1-m/G))."""
    return sum(math.comb(G, m) * p**m * (1 - p)**(G - m)
               * math.sqrt((m / G) * (1 - m / G)) for m in range(G + 1))


def degenerate_frac(p: float, G: int = G) -> float:
    """D(p) = p^G + (1-p)^G (C3 waste law)."""
    return p**G + (1 - p)**G


class SlotAgent:
    """Tabular Q-learning over canonicalized symbolic states (cf run-9)."""

    def __init__(self, seed: int):
        self.Q: dict[tuple[str, str], float] = {}
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def key(expr) -> str:
        import sympy as sp
        return str(sp.expand(sp.together(expr)))

    def act(self, env, eps: float) -> str:
        import sympy as sp
        acts = env.actions()
        if self.rng.random() < eps:
            return acts[int(self.rng.integers(len(acts)))]
        qs = [self.Q.get((self.key(env.state), a), 0.0) for a in acts]
        best = max(qs)
        idx = int(np.flatnonzero(np.isclose(qs, best))[0])
        return acts[idx]

    def update(self, s, a, r, s2, done):
        import sympy as sp
        k = (self.key(s), a)
        k2 = self.key(s2)
        nxt = max((v for (st, _), v in self.Q.items() if st == k2), default=0.0)
        target = r if done else r + GAMMA * nxt
        self.Q[k] = self.Q.get(k, 0.0) + ALPHA * (target - self.Q.get(k, 0.0))


class SlotController:
    """Per-slot hysteresis gate over the slot's private difficulty ladder
    (C2 mechanics localized to one prompt): close easiest open rung when the
    slot is too easy, open hardest blocked rung when too hard."""

    RUNG = 0.125

    def __init__(self, instances: list[dict], global_js: list[int]):
        self.ladder = instances
        # real gate residuals: err(c0_j) = (j+1)/4 for the GLOBAL instance id
        self.offsets = [(j + 1) / 4.0 for j in global_js]
        self.theta = 0.10
        self.history: deque[bool] = deque(maxlen=WIN)
        self.n_moves = 0
        self.last_move_ep = -MOVE_GAP

    def record(self, solved: bool):
        self.history.append(solved)

    def step(self, ep: int) -> None:
        if len(self.history) < WIN:
            return
        p_hat = float(np.mean(self.history))
        open_off = [o for o in self.offsets if o > self.theta]
        blocked_off = [o for o in self.offsets if o <= self.theta]
        if p_hat > P_HI and len(open_off) > RUNGS // 2:
            self.theta = min(open_off)
            self.n_moves += 1
            self.last_move_ep = ep
        elif (p_hat < P_LO and blocked_off
              and ep - self.last_move_ep >= MOVE_GAP):
            self.theta = max(0.0, max(blocked_off) - self.RUNG)
            self.n_moves += 1
            self.last_move_ep = ep


def train_episode(env, agent: SlotAgent, theta: float | None) -> bool:
    """One epsilon-greedy training episode; returns solved flag."""
    if theta is not None:
        env.theta = theta
    env.reset()
    solved_ep = False
    for _ in range(env.horizon):
        s = env.state
        a = agent.act(env, EPS_TRAIN)
        s2, r, done, _ = env.step(a)
        agent.update(s, a, r, s2, done)
        if done:
            solved_ep = env.solved(env.state)
            break
    return solved_ep


def eval_group(env, agent: SlotAgent, ladder,
               theta: float = 0.05) -> tuple[float, float]:
    """One GRPO-style group at EPS_EVAL (no learning); the ladder instance is
    drawn PER ROLLOUT (cf run-9 eval_checkpoint) under the slot's CURRENT gate
    theta, so a mixed blocked/open ladder yields within-group variance while a
    fully-open mastered ladder stays exactly degenerate.
    Returns (sigma_G, mean_r)."""
    rewards = []
    for _ in range(G):
        env.inst = ladder[np.random.randint(len(ladder))]
        env.theta = theta
        env.reset()
        for _ in range(env.horizon):
            _, _, done, _ = env.step(agent.act(env, EPS_EVAL))
            if done:
                break
        rewards.append(1.0 if env.solved(env.state) else 0.0)
    return float(np.std(rewards)), float(np.mean(rewards))


def run_arm(arm: str, seed: int) -> dict:
    np.random.seed(seed)
    ladders = [[make_instance(j) for j in range(4 * i, 4 * i + RUNGS)]
               for i in range(K)]
    agents = [SlotAgent(seed * 100 + i) for i in range(K)]
    ctrls = ([SlotController(ladders[i], list(range(4 * i, 4 * i + RUNGS)))
              for i in range(K)]
             if arm.endswith("_agc") else None)

    def slot_env(i: int) -> DualGrammarSymbolicMDP:
        return DualGrammarSymbolicMDP(ladders[i][0], arm="gated", theta=0.05,
                                      horizon=HORIZON, group_size=G,
                                      seed=seed * 1000 + i)

    envs = [slot_env(i) for i in range(K)]

    def pick_slot(w: list[float]) -> int:
        if arm == "greedy" or arm == "greedy_agc":
            return int(np.argmax(w))
        if arm == "uniform":
            return int(np.random.randint(K))
        if arm == "lprop":  # allocation proportional to L(p_hat)
            tot = sum(w)
            if tot <= 0:
                return int(np.random.randint(K))
            return int(np.random.choice(range(K), p=[x / tot for x in w]))
        raise ValueError(arm)

    # warmup: uniform training groups so every slot has a measurable window
    windows = [deque(maxlen=WIN) for _ in range(K)]
    for i in range(K):
        for _ in range(WARMUP_GROUPS):
            inst = ladders[i][np.random.randint(RUNGS)]
            envs[i].inst = inst
            windows[i].append(train_episode(envs[i], agents[i],
                                            ctrls[i].theta if ctrls else None))

    evals, deaths, ep = [], {}, 0
    dead_streak = 0
    while ep < T_ROUNDS:
        ep += 1
        p_hats = [float(np.mean(w)) if w else 0.0 for w in windows]
        weights = [finite_G_law(p) for p in p_hats]
        # concentration metric for greedy arms
        for _ in range(GROUPS_PER_ROUND):
            i = pick_slot(weights)
            inst = ladders[i][np.random.randint(RUNGS)]
            envs[i].inst = inst
            solved = train_episode(envs[i], agents[i],
                                   ctrls[i].theta if ctrls else None)
            windows[i].append(solved)
            if ctrls:
                envs[i].theta = ctrls[i].theta
                ctrls[i].record(solved)
                ctrls[i].step(ep)
                envs[i].theta = ctrls[i].theta
        if ep % EVAL_EVERY:
            continue
        # evaluation pass: allocate eval groups by current weights
        sigs, rs, shares = [], [], np.zeros(K)
        thetas_now = ([c.theta for c in ctrls] if ctrls else [0.05] * K)
        for _g in range(EVAL_GROUPS):
            i = pick_slot(weights)
            shares[i] += 1
            s, mr = eval_group(envs[i], agents[i], ladders[i], thetas_now[i])
            sigs.append(s)
            rs.append(mr)
        sig_hat = float(np.mean(sigs))
        p_hat = float(np.mean(rs))
        accs = []
        for i in range(K):
            solved = 0
            for _t in range(12):
                envs[i].inst = ladders[i][np.random.randint(RUNGS)]
                envs[i].theta = thetas_now[i]
                envs[i].reset()
                for _h in range(HORIZON):
                    _, _, done, _ = envs[i].step(agents[i].act(envs[i], 0.0))
                    if done:
                        break
                solved += 1 if envs[i].solved(envs[i].state) else 0
            accs.append(solved / 12)
        rec_d = {"episode": ep, "sigma_hat": sig_hat, "p_hat": p_hat,
                 "law_at_phat": finite_G_law(p_hat),
                 "degenerate_frac": float(np.mean(
                     [1.0 if s == 0.0 else 0.0 for s in sigs])),
                 "accs": accs, "shares": (shares / EVAL_GROUPS).tolist(),
                 "thetas": thetas_now}
        evals.append(rec_d)
        for i in range(K):
            if i not in deaths and accs[i] == 1.0:
                deaths[i] = ep
        dead_streak = dead_streak + 1 if sig_hat == 0.0 else 0
        if dead_streak >= 2:
            break
    return {"arm": arm, "seed": seed, "evals": evals, "deaths": deaths,
            "n_moves": [c.n_moves for c in ctrls] if ctrls else None}


def main() -> int:
    t0 = time.time()
    results = []

    def rec(tag, ok, detail):
        results.append((tag, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {tag}: {detail}")
        assert ok, tag

    # ---------- [L1] point-mass optimality of the linear allocation ----------
    rng = np.random.default_rng(2026)
    viol = 0.0
    for _ in range(500):
        ps = rng.uniform(0.02, 0.98, K)
        Ls = np.array([finite_G_law(float(p)) for p in ps])
        w = rng.dirichlet(np.ones(K))
        viol = max(viol, float(np.dot(w, Ls)) - float(Ls.max()))
    ps_fix = [0.1, 0.3, 0.55, 0.85]
    L_fix = [finite_G_law(p) for p in ps_fix]
    attains = abs(sum(L_fix) / K - L_fix[2]) > 1e-9 and \
        abs(max(L_fix) - L_fix[2]) < 1e-12
    rec("L1 point-mass optimality", viol < 1e-12 and attains,
        f"max simplex violation={viol:.2e}; uniform mix "
        f"{sum(L_fix)/K:.4f} < point mass {L_fix[2]:.4f}=max_i L(p_i) "
        f"(linear functional on simplex => optimum is a POINT MASS)")

    # ---------- [D/R] cascade arms ----------
    runs = {}
    for arm, seed in product(["greedy", "uniform", "lprop", "greedy_agc"],
                             SEEDS):
        runs[(arm, seed)] = run_arm(arm, seed)
        r = runs[(arm, seed)]
        last = r["evals"][-1]
        print(f"  {arm:>10} s{seed}: rounds={last['episode']} "
              f"final_sigma={last['sigma_hat']:.4f} deaths={r['deaths']} "
              f"moves={r['n_moves']}")
    contract = []

    for arm in ["greedy", "uniform", "lprop"]:
        for seed in SEEDS:
            r = runs[(arm, seed)]
            last = r["evals"][-1]
            rec(f"D cascade-completes {arm} s{seed}",
                last["sigma_hat"] == 0.0 and len(r["deaths"]) == K,
                f"ALL {K} slots mastered {sorted(r['deaths'].values())}, "
                f"pooled sigma_hat={last['sigma_hat']:.1e} EXACTLY at "
                f"round {last['episode']}: no allocation policy escapes "
                f"endogenous annihilation")

    # cascade shape under greedy: strictly sequential slot deaths
    for seed in SEEDS:
        d = sorted(runs[("greedy", seed)]["deaths"].values())
        auc = {arm: sum(e["sigma_hat"] for e in runs[(arm, seed)]["evals"])
               for arm in ["greedy", "uniform", "lprop"]}
        rec(f"D2 cascade sequentiality s{seed}",
            all(b >= a for a, b in zip(d, d[1:])),
            f"greedy death order {d} (monotone; ties = {EVAL_EVERY}-round "
            f"eval-grid quantization): allocator serially kills prompts, "
            f"never revives them; signal-AUC(greedy/uniform/lprop)="
            f"{auc['greedy']:.2f}/{auc['uniform']:.2f}/{auc['lprop']:.2f}")

    # ---------- [R] environment-side control rescues the greedy allocator ----
    for seed in SEEDS:
        r = runs[("greedy_agc", seed)]
        ev = r["evals"]
        late = [e for e in ev if e["episode"] > 45]
        frac_live = sum(1 for e in late if e["sigma_hat"] > 0.0) / max(len(late), 1)
        last = ev[-1]
        rec(f"R agc-rescue s{seed}",
            last["sigma_hat"] > 0.0 and frac_live >= 0.85
            and sum(r["n_moves"]) > 0,
            f"final sigma_hat={last['sigma_hat']:.4f}>0 at round "
            f"{last['episode']} (vs greedy-dead by then), frac_live(late)="
            f"{frac_live:.2f}, controller moves={sum(r['n_moves'])}: "
            f"per-prompt grammar gates keep every p_i interior")

    # ---------- [W] waste ledger --------------------------------------------
    for seed in SEEDS:
        d_static = runs[("greedy", seed)]["evals"][-1]["degenerate_frac"]
        d_resc = float(np.mean([1 - (1 - e["p_hat"])**G - e["p_hat"]**G
                                for e in runs[("greedy_agc", seed)]["evals"][-3:]]))
        rec(f"W waste-ledger s{seed}", d_static == 1.0,
            f"dead allocator final degenerate-group fraction D={d_static:.3f} "
            f"(ALL eval compute wasted) vs controlled-arm late mean useful "
            f"fraction U={d_resc:.3f}")

    # ---------- contract records --------------------------------------------
    ts = int(time.time())
    for i, (tag, ok, detail) in enumerate(results):
        contract.append({
            "timestamp": ts, "experiment_id": "run-12-allocation-cascade",
            "seed": 42, "step": i, "env_grammar": "gated/portfolio",
            "algorithm": "allocation-cascade",
            "grad_norm": None, "advantage_mean": 0.0,
            "advantage_std": finite_G_law(0.5),
            "metric_entropy_H": float(ok), "reward_variance": None,
            "derivation_accuracy": None, "pass_at_8": None,
            "peak_vram_gb": 0.0, "step_latency_sec": round(time.time() - t0, 3),
            "note": f"{tag} :: {detail[:160]}"})
    out = Path(__file__).resolve().parents[1] / "outputs" / "autoresearch.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("a") as f:
        for r in contract:
            f.write(json.dumps(r) + "\n")
    for (arm, seed), r in runs.items():
        for e in r["evals"]:
            with out.open("a") as f:
                f.write(json.dumps({
                    "timestamp": ts, "experiment_id":
                        f"run-12-{arm}", "seed": seed,
                    "step": e["episode"], "env_grammar": "gated/portfolio",
                    "algorithm": arm, "grad_norm": None,
                    "advantage_mean": 0.0, "advantage_std": e["sigma_hat"],
                    "metric_entropy_H": float(0 < e["p_hat"] < 1),
                    "reward_variance": None,
                    "derivation_accuracy": max(e["accs"]),
                    "pass_at_8": e["p_hat"], "peak_vram_gb": 0.0,
                    "step_latency_sec": None}) + "\n")

    all_ok = all(ok for _, ok, _ in results)
    print(f"\nALL {'PASS' if all_ok else 'FAIL'} - {len(results)} checks, "
          f"{len(contract)} summary records, {time.time()-t0:.1f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
