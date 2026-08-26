"""Dual-grammar symbolic derivation MDP (M2).

Generalizes legacy src/sympy_mdp_env.py into a two-grammar environment used to
study Advantage Annihilation (Thm 1), Metric Entropy Recovery (Thm 3), and
Saturation Re-Collapse / Grammar Budget Law (Thm 4):

  A_EPG : equivalence-PRESERVING grammar -- verifier-invariant rewrites. The
          reward is constant on the entire reachable set => sigma_G = 0.
  A_ETG : equivalence-TRANSFORMING grammar -- solution-set-preserving sound
          inference (infer_C) that changes the verifier class. Gated by a
          budget theta = f(err): applicable only while err(theta gate) is
          above threshold, pinning success-rate p at an interior optimum.

Verifier uses fast single-point numeric evaluation (~100x faster than
sp.simplify rollouts, per run-2 insight); soundness of infer_C is validated
symbolically in experiments/run-5_env_validation.py.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sp

EPG_OPS: List[str] = [
    "expand", "simplify", "factor", "together", "cancel", "factor_terms",
]
ETG_OPS: List[str] = ["infer_C"]
w, h0, k, x = sp.symbols("w h0 k x", positive=True)
C = sp.symbols("C")
SUBS = {w: 1.0, h0: 0.1, k: 1.0, x: 0.5}


def make_instance(j: int) -> Dict[str, object]:
    """Build instance j: linear constraint Eq(lhs, rhs) in unknown C, a wrong
    initial candidate c0, and the instance-specific ground-truth value."""
    pad = (sp.sin(x) ** 2 + sp.cos(x) ** 2 - 1) ** (j % 2)
    core = C * k * sp.cosh(k * h0)
    lhs = sp.expand(core * (1 + pad) + (x - x) * core * j)
    constraint = sp.Eq(lhs, sp.expand(-w * h0))
    sols = sp.solve(constraint, C)
    if len(sols) != 1:
        raise ValueError(f"instance {j} not uniquely solvable: {sols}")
    truth = sols[0]
    true_num = float(sp.N(truth.subs(SUBS)))
    c0 = sp.nsimplify(true_num + (j + 1) / 4.0)
    return {"constraint": constraint, "c0": c0, "truth": truth,
            "true_num": true_num, "j": j}


class DualGrammarSymbolicMDP:
    """Symbolic derivation MDP with selectable grammar arms.

    Purpose : Provide the paper's controlled environment: one state space,
              three action grammars (epg / gated / over_empowered) whose
              empowerment levels induce success rates p = 0, 0<p<1, p = 1.
    Inputs  : instance dict from make_instance; arm name; budget theta; seed;
              horizon; group size for GRPO-style rollouts.
    Outputs : step() transitions, rollout() returns, collect_group() GRPO
              groups with sigma_G, and structured log records matching the
              session logging contract (autoresearch_research.md).
    """

    def __init__(self, instance: Dict[str, object], arm: str = "gated",
                 theta: float = 0.05, horizon: int = 8, group_size: int = 8,
                 seed: Optional[int] = None,
                 include_rewrite_cosh: bool = False):
        self.inst = instance
        self.arm = arm
        self.theta = theta
        self.horizon = horizon
        self.group_size = group_size
        self.rng = random.Random(seed)
        # ponytail: opt-in non-canonicalizing EPG op (cosh->exp identity) used
        # only by run-8 to break solved-class confluence; default off keeps
        # every prior run's action set unchanged.
        self.include_rewrite_cosh = include_rewrite_cosh
        self.reset()

    def _constraint_sols(self) -> Optional[List[sp.Expr]]:
        """Memoized unique solution of the instance constraint (None if not unique).
        Keyed by constraint string: instances differ (the sin^2+cos^2-1 pad is
        NOT auto-simplified by SymPy), so a bare cache returns wrong roots."""
        ckey = str(self.inst["constraint"])
        if not hasattr(self, "_sols_cache") or self._sols_cache[0] != ckey:
            sols = sp.solve(self.inst["constraint"], C)
            self._sols_cache = (ckey, sols if len(sols) == 1 else None)
        return self._sols_cache[1]

    def reset(self) -> sp.Expr:
        """Reset to the initial wrong candidate."""
        self.state = self.inst["c0"]
        self.steps = 0
        return self.state

    def num_err(self, expr: sp.Expr) -> float:
        """Fast single-point numeric residual |candidate - truth|. The
        evaluation point defaults to the trig-family SUBS but may be carried
        per-instance ('subs' key), enabling second-family instances (run-23)
        without touching any prior artifact."""
        try:
            subs = self.inst.get("subs", SUBS)
            return abs(float(sp.N(expr.subs(subs)) - self.inst["true_num"]))
        except Exception:
            return 10.0

    def solved(self, expr: sp.Expr, tol: float = 1e-6) -> bool:
        return self.num_err(expr) < tol

    def actions(self) -> List[str]:
        """Applicable action set under the current grammar arm and gate."""
        acts = list(EPG_OPS)
        if self.include_rewrite_cosh:
            acts.append("rewrite_cosh")
        if self.arm == "gated":
            # ponytail: fixed theta=0.05 gate; sweep externally for budget law
            if self.num_err(self.state) > self.theta:
                acts += list(ETG_OPS)
        elif self.arm == "over_empowered":
            acts += list(ETG_OPS)
        elif self.arm != "epg":
            raise ValueError(self.arm)
        return acts

    def step(self, action: str) -> Tuple[sp.Expr, float, bool, Dict[str, float]]:
        """Apply one grammar op; reward = 1.0 iff transition enters solved class."""
        prev_solved = self.solved(self.state)
        if action == "infer_C":
            sols = self._constraint_sols()
            if sols is not None:
                self.state = sp.expand(sols[0])
        elif action == "rewrite_cosh":
            try:
                new_state = self.state.rewrite(sp.exp)
                if new_state is not None:
                    self.state = new_state
            except Exception:
                pass  # no-op when no hyperbolic function present
        else:
            fn = {"expand": sp.expand, "simplify": sp.simplify,
                  "factor": sp.factor, "together": sp.together,
                  "cancel": sp.cancel, "factor_terms": sp.factor_terms}[action]
            try:
                self.state = fn(sp.together(self.state))
            except Exception:
                pass
        self.steps += 1
        now_solved = self.solved(self.state)
        reward = 0.0
        if now_solved:
            reward = 1.0
        done = self.steps >= self.horizon or (now_solved and not prev_solved)
        return self.state, reward, done, {
            "err": self.num_err(self.state), "steps": self.steps}

    def rollout(self) -> float:
        """One episode; terminal reward 1.0 iff final state verifies."""
        self.reset()
        for _ in range(self.horizon):
            acts = self.actions()
            # ponytail: over_empowered = rational policy always fires the
            # available solver; a learned policy would learn this instantly.
            action = "infer_C" if (self.arm == "over_empowered"
                                   and "infer_C" in acts) else self.rng.choice(acts)
            _, r, done, _ = self.step(action)
            if done:
                break
        return 1.0 if self.solved(self.state) else 0.0

    def collect_group(self, n_groups: int = 150
                      ) -> Tuple[np.ndarray, float, float, float]:
        """GRPO-style groups.

        Outputs : (per-group std array, mean sigma_G, success rate p_hat,
                   mean reward variance across groups).
        """
        stds, means, rewards_all = [], [], []
        for _ in range(n_groups):
            rewards = [self.rollout() for _ in range(self.group_size)]
            rewards_all.append(rewards)
            stds.append(float(np.std(rewards)))
            means.append(float(np.mean(rewards)))
        self.reset()
        arr = np.array(stds)
        return arr, float(arr.mean()), float(np.mean(means)), \
            float(np.var(np.concatenate(rewards_all)))

    def log_record(self, sigma_g: float, p_hat: float, reward_var: float,
                   seed: int) -> Dict[str, object]:
        """Structured record matching autoresearch_research.md contract."""
        return {
            "env_grammar": self.arm, "algorithm": "random-rollout-audit",
            "seed": seed, "advantage_std": sigma_g, "advantage_mean": 0.0,
            "metric_entropy_H": float(p_hat > 0.0 and p_hat < 1.0),
            "reward_variance": reward_var,
            "derivation_accuracy": p_hat, "pass_at_8": p_hat,
            "step_latency_sec": None, "grad_norm": None, "peak_vram_gb": 0.0,
        }


if __name__ == "__main__":
    inst = make_instance(1)
    for arm in ["epg", "gated", "over_empowered"]:
        env = DualGrammarSymbolicMDP(inst, arm=arm, seed=42)
        _, s, p, v = env.collect_group(n_groups=30)
        print(f"{arm:>14}: sigma_G={s:.3e} p={p:.3f} var={v:.3e}")
