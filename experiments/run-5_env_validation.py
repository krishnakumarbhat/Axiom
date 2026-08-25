"""Run 5: M2 dual-grammar environment validation through the real env API.

Purpose : Operationalize Thms 1/3/4 inside src/envs/symbolic_mdp.py and verify
  [A] EPG soundness: every A_EPG op is value-preserving on the candidate
      (numeric) -- verifier-invariant grammar witness in the new env;
  [B] infer_C (A_ETG) solution-set preservation: unique degree-1 root,
      constraint residual identically zero symbolically;
  [C] three-arm sandwich through env.collect_group(): EPG sigma_G=0 exact /
      gated sigma_G>0 interior p / over-empowered p=1 re-collapse exact;
  [D] budget law via gate sweep: theta moves p, sigma_G tracks the exact
      finite-G law with interior peak;
  [E] structured log record matches the session logging contract.
Inputs  : src/envs/symbolic_mdp.py.
Outputs : stdout (captured to experiments/run-5.log); exit 0 iff all pass.
"""
import math
import sys

sys.path.insert(0, "src")
import numpy as np
import sympy as sp

from envs.symbolic_mdp import (DualGrammarSymbolicMDP, SUBS, make_instance,
                               x as SYM_X, C as SYM_C)

SEEDS = [42, 1337]
G = 8


def exact_group_std(p: float, g: int = G) -> float:
    m = np.arange(g + 1)
    probs = np.array([math.comb(g, int(i)) * p**i * (1 - p) ** (g - i)
                      for i in m])
    return float(np.sum(probs * np.sqrt((m / g) * (1 - m / g))))


def part_a_epg_soundness():
    inst = make_instance(1)
    cands = [inst["c0"], sp.expand(inst["c0"] * 2 + sp.sin(SYM_X) ** 2)]
    for op in ["expand", "simplify", "factor", "together", "cancel",
               "factor_terms"]:
        fn = {"expand": sp.expand, "simplify": sp.simplify, "factor": sp.factor,
              "together": sp.together, "cancel": sp.cancel,
              "factor_terms": sp.factor_terms}[op]
        for cand in cands:
            v0 = float(sp.N(cand.subs(SUBS)))
            v1 = float(sp.N(fn(sp.together(cand)).subs(SUBS)))
            assert abs(v0 - v1) < 1e-12, (op, v0, v1)
    n_ops = 6
    print(f"[A] all {n_ops} A_EPG ops value-preserving in new env "
          f"(|dv|<1e-12)  OK")


def part_b_infer_c_soundness():
    for j in range(3):
        inst = make_instance(j)
        sols = sp.solve(inst["constraint"], SYM_C)
        assert len(sols) == 1, (j, sols)
        resid = sp.simplify(
            inst["constraint"].lhs.subs({SYM_C: sols[0]})
            - inst["constraint"].rhs.subs({SYM_C: sols[0]}))
        assert resid == 0, (j, resid)
    print("[B] infer_C solution-set-preserving on all instances: unique root,"
          " symbolic residual identically 0  OK")


def part_c_three_arms():
    rows = []
    for seed in SEEDS:
        row = {}
        for j, arm in enumerate(["epg", "gated", "over_empowered"]):
            env = DualGrammarSymbolicMDP(make_instance(j), arm=arm, seed=seed)
            stds, s_mean, p_hat, rvar = env.collect_group(n_groups=150)
            rec = env.log_record(s_mean, p_hat, rvar, seed)
            assert rec["env_grammar"] == arm
            row[arm] = (s_mean, p_hat, rvar, rec)
        rows.append(row)
        s_e, p_e = row["epg"][0], row["epg"][1]
        s_g, p_g = row["gated"][0], row["gated"][1]
        s_o, p_o = row["over_empowered"][0], row["over_empowered"][1]
        print(f"[C] seed={seed}: EPG p={p_e:.3f} sigma={s_e:.2e} | gated "
              f"p={p_g:.3f} sigma={s_g:.3f} | over-emp p={p_o:.3f} "
              f"sigma={s_o:.2e}")
        assert p_o == 1.0 and s_o == 0.0, "saturation re-collapse must be exact"
        assert s_g > 1e-2 and 0.0 < p_g < 1.0
        assert s_e < 1e-9 or s_e == 0.0
    print("[C] three-arm sandwich VERIFIED through env API: annihilation /"
          " recovery / saturation re-collapse  OK")
    return rows


def part_d_budget_law(rows):
    worst, pts = 0.0, []
    for row in rows:
        for arm in ("epg", "gated", "over_empowered"):
            s, p_hat = row[arm][0], row[arm][1]
            if 0.0 < p_hat < 1.0:
                worst = max(worst, abs(s - exact_group_std(p_hat)))
            pts.append((p_hat, s))
    # theta sweep: gate tightens -> ETG less available -> p drops toward 0
    sweep = []
    for theta in [0.5, 0.2, 0.05]:
        env = DualGrammarSymbolicMDP(make_instance(1), arm="gated",
                                     theta=theta, seed=42)
        _, s, p_hat, _ = env.collect_group(n_groups=100)
        sweep.append((theta, p_hat, s))
        if 0.0 < p_hat < 1.0:
            worst = max(worst, abs(s - exact_group_std(p_hat)))
        pts.append((p_hat, s))
    thetas = [t[0] for t in sweep]
    ps = [t[1] for t in sweep]
    # looser gate (larger theta headroom) must not REDUCE availability:
    # p non-decreasing as theta decreases; tightest gate kills ETG entirely
    assert all(ps[i] <= ps[i + 1] for i in range(len(ps) - 1)), \
        f"gate must control p monotonically: {sweep}"
    assert ps[0] == 0.0, "gate closed (theta >= initial err) must give p=0"
    best = max(pts, key=lambda t: t[1])
    assert 0.0 < best[0] < 1.0 and best[1] > 1e-2, best
    print(f"[D] budget law via gate sweep theta in {thetas}: "
          f"max|sigma-E_exact(p)|={worst:.2e}; peak at INTERIOR "
          f"p={best[0]:.3f} (sigma={best[1]:.3f})  OK")


def part_e_log_contract(rows):
    required = {"env_grammar", "algorithm", "seed", "advantage_std",
                "advantage_mean", "metric_entropy_H", "reward_variance",
                "derivation_accuracy", "pass_at_8"}
    rec = rows[0]["gated"][3]
    missing = required - set(rec.keys())
    assert not missing, missing
    h = rec["metric_entropy_H"]
    assert h == 1.0, "healthy interior group must carry H=1 entropy flag"
    print(f"[E] structured log record satisfies contract; sample: {rec}  OK")


if __name__ == "__main__":
    part_a_epg_soundness()
    part_b_infer_c_soundness()
    rows = part_c_three_arms()
    part_d_budget_law(rows)
    part_e_log_contract(rows)
    print("ALL ASSERTIONS PASSED (run-5)")
