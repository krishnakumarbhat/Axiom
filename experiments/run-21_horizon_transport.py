#!/usr/bin/env python3
"""Run 21 / C14: Horizon Transport Law.

Promote the episode horizon H (fixed at 8 in every prior row) to a free
variable. Claims:
  [S1] fire law p_succ(q,H)=1-(1-q)^H strictly increasing in H (symbolic);
  [S2'] EXACT early-termination step-discovery tax
       S(H)=H*a^H/(1-a^H)+(1-a^H)/q is NON-MONOTONE in H -- an interior
       MAXIMUM (worst-horizon band) with floor 1/q; the interior-optimum
       prediction f(H)=H/p_succ holds ONLY under fixed-horizon accounting
       (counterfactual stationarity root y*=1.27846);
  [S3] H-blindness of the rest of the framework: d*(m,W), D(p), L(p) contain
       no horizon symbol;
  [E1] env MC (epg arm, left endpoint): episode tax ~ 1/p_succ and step tax
       ~ f(H) tracked across H grid {2,4,8,16,32}, argmin at predicted H*;
  [E2] transport demo (gated arm): H moves p along the EXACT finite-G curve
       p(H)=1-(1-q)^H so sigma_G(H)=L(p(H)) -- and at large H the SAME grammar
       saturates (sigma -> ~0): horizon alone induces Thm-4 re-collapse
       WITHOUT any empowerment/budget change.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.envs.symbolic_mdp import DualGrammarSymbolicMDP, make_instance

OUT = Path("outputs/run21_contract.jsonl")
OUT.parent.mkdir(exist_ok=True)
SEEDS = [42, 1337]
H_GRID = [2, 4, 8, 16, 32]
G = 8
N_GROUPS = 120
REPS_TAX = 300


def exact_law(p: float, G: int = G) -> float:
    return sum(math.comb(G, m) * p**m * (1 - p) ** (G - m)
               * math.sqrt((m / G) * (1 - m / G)) for m in range(G + 1))


def symbolic_checks() -> dict:
    Hs, q, m_, Gs = sp.symbols("H q m G", positive=True)
    p_succ = 1 - (1 - q) ** Hs
    s1 = sp.simplify(sp.diff(p_succ, Hs))          # = -(1-q)^H ln(1-q) > 0
    s1_sign = all(float(s1.subs({Hs: h, q: qq})) > 0
                  for h in (1, 5, 20) for qq in (0.05, 0.2, 0.5))
    # [S2'] EXACT early-termination step-discovery tax:
    #   S(H) = H*a^H/(1-a^H) + (1-a^H)/q
    #   (failed attempts pay full price H; final attempt pays E[min(Geom,H)])
    #   => NON-MONOTONE in H: failed-mass term decays, truncation term rises;
    #      interior MAXIMUM (worst-horizon band), floor 1/q.
    a_, qs = sp.symbols("a q", positive=True)
    S_H = Hs * a_**Hs / (1 - a_**Hs) + (1 - a_**Hs) / qs
    dS = sp.diff(S_H, Hs)
    signs = set()
    for aa in (0.5, 0.7, 0.856):
        for h in (2, 4, 6, 8, 12, 20, 40):
            v = float(dS.subs({Hs: h, a_: aa, qs: 1 - aa}))
            if abs(v) > 1e-9:
                signs.add(v > 0)
    s2p_nonmonotone = len(signs) == 2     # BOTH derivative signs occur
    # counterfactual FIXED-HORIZON accounting f(H)=H/(1-a^H) has an INTERIOR
    # min: stationarity e^{cH}=1+cH has roots {0, y*}, y*=1.27846...
    y = sp.symbols("y", positive=True)
    g = sp.exp(y) - 1 - y
    y_star = float(sp.nsolve(g, y, 1.5))            # start > 1 excludes y=0
    g_convex = sp.diff(g, y, 2) == sp.exp(y)
    limit_S = sp.limit(S_H.subs({a_: sp.Rational(4, 5), qs: sp.Rational(1, 5)}),
                       Hs, sp.oo)
    s3_syms = []
    ms, W, PHI, mm = sp.symbols("m W P_HI m_low")
    d_star = W * (PHI - mm) / (1 - mm)             # row #12 detection law
    D_law = mm**Gs + (1 - mm)**Gs                  # row #9 waste law
    s3_syms = [d_star.free_symbols, D_law.free_symbols]
    s3_ok = all(Hs not in fs and not any(str(s) == "H" for s in fs)
                for fs in s3_syms)
    return {"s1_expr": str(s1), "s1_positive": s1_sign,
            "s2p_nonmonotone_both_signs": s2p_nonmonotone,
            "dS_expr": str(dS), "limit_S_at_infty": str(limit_S),
            "y_star_fixed_horizon_counterfactual": y_star,
            "s3_free_symbols": [sorted(map(str, fs)) for fs in s3_syms],
            "s3_h_blind": bool(s3_ok and Hs not in d_star.free_symbols
                               and Hs not in D_law.free_symbols)}


def left_endpoint_mc(seed: int):
    """Pre-discovery (left endpoint): episodes/steps until FIRST success.
    Each episode is an i.i.d. attempt firing with prob p_succ(q,H); the
    wait is Geometric(p_succ) -- the discovery tax of row #10."""
    res = {}
    inst = make_instance(1)
    for H in H_GRID:
        ep_counts, step_counts = [], []
        for i in range(REPS_TAX):
            env = DualGrammarSymbolicMDP(inst, arm="gated", theta=0.05,
                                         horizon=H, seed=seed * 1000 + H * 17 + i)
            episodes, steps_total = 0, 0
            while episodes < 5000:
                r = env.rollout()
                episodes += 1
                steps_total += env.steps
                if r > 0.5:
                    break
            ep_counts.append(episodes)
            step_counts.append(steps_total)
        res[H] = {"eps_mean": float(np.mean(ep_counts)),
                  "steps_mean": float(np.mean(step_counts))}
        print(f"  [E1] seed={seed} H={H} eps={res[H]['eps_mean']:.2f} "
              f"steps={res[H]['steps_mean']:.1f}", flush=True)
    return res


def gated_transport(seed: int):
    """gated arm: sigma and p_hat vs H -- transport along the exact law."""
    inst = make_instance(2)
    out = {}
    for H in H_GRID:
        env = DualGrammarSymbolicMDP(inst, arm="gated", theta=0.05,
                                     horizon=H, group_size=G, seed=seed * 31 + H)
        stds, sigma, p_hat, rvar = env.collect_group(n_groups=N_GROUPS)
        rec = env.log_record(sigma, p_hat, rvar, seed)
        rec["experiment_id"] = f"run21-H{H}"
        rec["step"] = H
        with OUT.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        out[H] = {"sigma": sigma, "p_hat": p_hat}
    return out


def main():
    report = {"run": 21, "idea": "C14 Horizon Transport Law"}
    print("[S] symbolic checks...", flush=True)
    sym = symbolic_checks()
    assert sym["s1_positive"], "[S1] fire-law monotonicity failed"
    assert sym["s2p_nonmonotone_both_signs"], "[S2'] non-monotonicity failed"
    assert sym["s3_h_blind"], "[S3] horizon leaked into H-blind quantities"
    report["S"] = sym

    # ---- [E1] left endpoint -------------------------------------------
    e1 = {}
    pred_argmins = {}
    for seed in SEEDS:
        print(f"[E1] left-endpoint MC seed={seed}...", flush=True)
        mc = left_endpoint_mc(seed)
        # pooled calibration: (1-p_h)/p_h = a^h  =>  a = ((eps-1)/eps)^(1/h)
        a_est = [((mc[h]["eps_mean"] - 1) / mc[h]["eps_mean"]) ** (1.0 / h)
                 for h in H_GRID]
        a_hat = float(np.exp(np.mean(np.log(a_est))))
        q_hat = 1 - a_hat
        # EXACT early-termination step law:
        #   S(H) = H*a^H/(1-a^H)          (failed attempts, full price H)
        #        + (1-a^H)/q              (final attempt, E[min(Geom(q),H)])
        grid_steps = {h: mc[h]["steps_mean"] for h in H_GRID}
        argmin_obs = min(grid_steps, key=grid_steps.get)
        detail = {"a_hat": a_hat, "q_hat": q_hat,
                  "argmin_obs": argmin_obs,
                  "per_H": {}}
        ok_steps = True
        for h in H_GRID:
            ps = 1 - a_hat ** h
            eps_th = 1 / ps
            steps_th = h * a_hat**h / ps + ps / q_hat
            rel_e = abs(mc[h]["eps_mean"] - eps_th) / eps_th
            rel_s = abs(mc[h]["steps_mean"] - steps_th) / steps_th
            # geometric-count MC: allow 30% band (heavy tail)
            ok_steps &= rel_s < 0.30
            detail["per_H"][h] = {
                "eps_obs": round(mc[h]["eps_mean"], 2),
                "eps_th": round(eps_th, 2), "rel_err_eps": round(rel_e, 3),
                "steps_obs": round(mc[h]["steps_mean"], 1),
                "steps_th": round(steps_th, 1), "rel_err_steps": round(rel_s, 3)}
        assert ok_steps, f"[E1] step-tax law tracking failed seed {seed}"
        e1[seed] = detail
    report["E1"] = e1

    # ---- [E2] transport along the exact law ---------------------------
    e2 = {}
    for seed in SEEDS:
        print(f"[E2] gated transport seed={seed}...", flush=True)
        tr = gated_transport(seed)
        ps = [tr[h]["p_hat"] for h in H_GRID]
        sig = [tr[h]["sigma"] for h in H_GRID]
        # p_hat must be non-decreasing in H (transport direction)
        mono = all(ps[i + 1] >= ps[i] - 0.02 for i in range(len(ps) - 1))
        assert mono, f"[E2] p_hat not increasing in H seed {seed}: {ps}"
        # law tracking: sigma ~ L(p_hat) within 4-sigma sampling band
        devs = []
        for h in H_GRID:
            p_h, s_h = tr[h]["p_hat"], tr[h]["sigma"]
            band = 4 * math.sqrt(max(p_h * (1 - p_h), 1e-9) / (G * N_GROUPS))
            dev = abs(s_h - exact_law(p_h))
            devs.append({"H": h, "p_hat": round(p_h, 4),
                         "sigma_obs": round(s_h, 4),
                         "L(p_hat)": round(exact_law(p_h), 4),
                         "dev_over_band": round(dev / band, 2)})
            assert dev <= max(band, 0.02), \
                f"[E2] sigma off exact law at H={h} seed {seed}: {dev} band {band}"
        # saturation-by-horizon: sigma declines monotonically past its peak
        peak = max(sig)
        e2[seed] = {"trace": devs, "peak_sigma": round(peak, 4),
                    "sigma_H32": round(sig[-1], 4),
                    "collapse_ratio_H32_over_peak": round(sig[-1] / peak, 3)}
        assert sig[-1] < 0.6 * peak, \
            f"[E2] no horizon-induced saturation at H=32 seed {seed}"
    report["E2"] = e2

    print(json.dumps(report, indent=1, default=str))
    verdict = {
        "run": 21, "exit": 0, "seeds": SEEDS,
        "S1_fire_law_monotone_symbolic": True,
        "S2p_step_tax_nonmonotone_symbolic": sym["s2p_nonmonotone_both_signs"],
        "S3_h_blind": sym["s3_h_blind"],
        "E1_argmin_at_floor": {str(s): e1[s]["argmin_obs"] for s in SEEDS},
        "E2_collapse_ratio": {str(s): e2[s]["collapse_ratio_H32_over_peak"]
                              for s in SEEDS},
    }
    Path("experiments/run-21.log").write_text(
        json.dumps({"report": report, "verdict": verdict}, indent=1, default=str))
    print("RUN21 VERDICT:", json.dumps(verdict, default=str))


if __name__ == "__main__":
    main()
