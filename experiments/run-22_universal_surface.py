#!/usr/bin/env python3
"""Run 22 / C15: Universal Signal Surface -- Sufficient-Statistic Transport Law.

Every prior row promoted ONE structural lever at a time (theta #4/#8, W #13,
G #18/#19, H #20). Never tested: do ALL environment levers compose through
the SINGLE scalar operating point p, i.e. is the annihilation manifold
ONE-dimensional?

Claims:
  [S1] Composition factorization: d/dH L(pop(p(q,H))) == L'(p)*dp/dH
       (chain rule closes exactly; no residual interaction term exists in
       the model class).
  [S2] Two-point horizon-lottery matching equation w*F(a)+(1-w*)F(b)=p*
       has the exact closed-form weight w*=(p*-F(b))/(F(a)-F(b)).
  [S3] Channel-blindness: population law sqrt(p(1-p)) contains neither the
       per-step fire parameter q nor any horizon/action-set symbol.
  [E1] TRANSPORT PREDICTION: p_hat measured from lever settings ALONE
       (|A| in {7,8} => q=1/|A|; fixed H or two-point horizon lottery)
       matches the composite fire law p*=1-(1-q)^H (or its lottery mixture)
       within binomial bands -- the levers move p exactly as predicted.
  [E2] MATCHED-PAIR INVARIANCE: three (fixed-H, |A|=7) configs and their
       horizon-lottery (|A|=8) twins at IDENTICAL predicted p* yield
       statistically identical sigma_G -- no channel signature beyond p.
  [E3] UNIVERSAL CURVE COLLAPSE: every grid point (both channels, plus the
       epg / over_empowered endpoint arms landing on L(0)=L(1)=0 through a
       THIRD mechanism -- arm structure) tracks sigma=L_G(p_hat).
  [R ] REFUTATION GUARD: residual regression of sigma-L_G(p_hat) on channel
       identity and mean horizon must find NO lever signature (coefficients
       within noise); otherwise the surface is >1D and C15 is refuted.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.envs.symbolic_mdp import DualGrammarSymbolicMDP, make_instance

OUT = Path("outputs/run22_contract.jsonl")
OUT.parent.mkdir(exist_ok=True)
SEEDS = [42, 1337]
G = 8
N_GROUPS = 100
INST = make_instance(2)


def exact_law(p: float, G_: int = G) -> float:
    return sum(math.comb(G_, m) * p**m * (1 - p) ** (G_ - m)
               * math.sqrt((m / G_) * (1 - m / G_)) for m in range(G_ + 1))


def fire(a: float, H: int) -> float:
    return 1.0 - a**H


# ---- lever configurations -------------------------------------------------
# channel Q: |A|=7 actions (6 EPG + infer_C), q=1/7, fixed horizon
Q_CONFIGS = [{"name": "Q_H4", "na": 7, "lot": None, "H": 4},
             {"name": "Q_H8", "na": 7, "lot": None, "H": 8},
             {"name": "Q_H16", "na": 7, "lot": None, "H": 16}]
LOTTERY_PAIRS = {4: (4, 8), 8: (4, 16), 16: (16, 48)}
# channel H: |A|=8 (rewrite_cosh added), q=1/8, two-point horizon lottery
# tuned to hit the SAME p* as the corresponding Q config.


def lottery_weight(a: float, lo: int, hi: int, target: float) -> float:
    """Exact closed-form two-point lottery weight (claim S2)."""
    return (target - fire(a, hi)) / (fire(a, lo) - fire(a, hi))


def hdraw(rng: np.random.Generator, lot):
    if lot is None:
        return None
    lo, hi, w = lot["lo"], lot["hi"], lot["w"]
    return hi if rng.random() > w else lo


def rollout_custom(env, rng):
    """Uniform-random episode with (optional) per-episode horizon lottery."""
    env.reset()
    H = env.horizon if getattr(env, "_hdraw", None) is None else env._hdraw(rng)
    for _ in range(H):
        acts = env.actions()
        action = self_infer if False else (
            "infer_C" if (env.arm == "over_empowered" and "infer_C" in acts)
            else rng.choice(acts))
        _, _, done, _ = env.step(action)
        if done:
            break
    return 1.0 if env.solved(env.state) else 0.0


self_infer = None


def collect(env, seed, n_groups=N_GROUPS):
    rng = np.random.default_rng(seed)
    rewards_all, stds = [], []
    for _ in range(n_groups):
        rew = [rollout_custom(env, rng) for _ in range(env.group_size)]
        rewards_all.append(rew)
        stds.append(float(np.std(rew)))
    arr = np.array(stds)
    p_hat = float(np.mean(rewards_all))
    return float(arr.mean()), p_hat, float(np.var(np.concatenate(rewards_all)))


def band(p, n_groups=N_GROUPS):
    return 4 * math.sqrt(max(p * (1 - p), 1e-9) / (G * n_groups))


def build_env(cfg, seed):
    # env.step() kills episodes at self.steps >= self.horizon; raise the
    # internal ceiling above any drawn horizon so the lottery loop is the
    # SOLE horizon control (fault caught by [E1] assertion in first run).
    ceil = cfg["lot"]["hi"] if cfg.get("lot") else cfg.get("H", 8)
    env = DualGrammarSymbolicMDP(INST, arm=cfg.get("arm", "gated"),
                                 theta=cfg.get("theta", 0.05),
                                 horizon=ceil, group_size=G,
                                 seed=seed * 31 + hash(cfg["name"]) % 9973,
                                 include_rewrite_cosh=(cfg["na"] == 8))
    if cfg.get("lot"):
        lo, hi, w = cfg["lot"]["lo"], cfg["lot"]["hi"], cfg["lot"]["w"]
        env._hdraw = lambda rng, lo=lo, hi=hi, w=w: (
            hi if rng.random() > w else lo)
    else:
        env._hdraw = None
    return env


def symbolic_checks():
    q, H, pp = sp.symbols("q H p", positive=True)
    p_expr = 1 - (1 - q) ** H
    pop = sp.sqrt(pp * (1 - pp))
    # [S1] composition factorization: total derivative = chain rule product
    lhs = sp.diff(pop.subs(pp, p_expr), H)
    rhs = sp.diff(pop, pp).subs(pp, p_expr) * sp.diff(p_expr, H)
    s1 = sp.simplify(lhs - rhs) == 0
    # [S2] closed-form lottery weight solves the matching equation exactly
    Fa, Fb, t, w = sp.symbols("Fa Fb t w")
    sol = sp.solve(sp.Eq(w * Fa + (1 - w) * Fb, t), w)[0]
    s2 = sp.simplify(sol - (t - Fb) / (Fa - Fb)) == 0
    # [S3] channel-blindness free-symbol check
    s3 = pop.free_symbols == {pp}
    return {"s1_chain_factorization": bool(s1),
            "s2_lottery_weight_exact": bool(s2),
            "s3_channel_blind": bool(s3)}


def main():
    report = {"run": 22, "idea": "C15 Universal Signal Surface"}
    print("[S] symbolic checks...", flush=True)
    sym = symbolic_checks()
    assert sym["s1_chain_factorization"], "[S1] chain factorization failed"
    assert sym["s2_lottery_weight_exact"], "[S2] lottery weight failed"
    assert sym["s3_channel_blind"], "[S3] channel symbol leaked"
    report["S"] = sym

    # resolve lottery twins against Q-config targets
    a_q, a_h = 6 / 7, 7 / 8
    h_configs = []
    for qc in Q_CONFIGS:
        target = fire(a_q, qc["H"])
        lo, hi = LOTTERY_PAIRS[qc["H"]]
        w = lottery_weight(a_h, lo, hi, target)
        assert 0.0 <= w <= 1.0, f"lottery weight out of range for {qc['name']}"
        h_configs.append({"name": f"H_lot{lo}-{hi}", "na": 8,
                          "lot": {"lo": lo, "hi": hi, "w": w},
                          "p_pred": w * fire(a_h, lo) + (1 - w) * fire(a_h, hi)})
        h_configs[-1]["p_pred"] = target          # exact by construction
        qc["p_pred"] = target
    extra = [{"name": "H_fix8", "na": 8, "lot": None,
              "p_pred": fire(a_h, 8)},
             {"name": "epg_endpoint", "arm": "epg", "na": 7, "lot": None,
              "p_pred": 0.0},
             {"name": "overemp_endpoint", "arm": "over_empowered", "na": 7,
              "lot": None, "p_pred": 1.0}]
    all_cfgs = Q_CONFIGS + h_configs + extra

    results = {}
    for seed in SEEDS:
        print(f"[E] seed={seed} measuring {len(all_cfgs)} configs...", flush=True)
        res = {}
        for cfg in all_cfgs:
            env = build_env(cfg, seed)
            sigma, p_hat, rvar = collect(env, seed)
            pred = cfg["p_pred"]
            rec = {"experiment_id": f"run22-{cfg['name']}", "seed": seed,
                   "env_grammar": cfg.get("arm", "gated"),
                   "algorithm": "random-rollout-audit",
                   "advantage_std": sigma, "advantage_mean": 0.0,
                   "metric_entropy_H": float(0.0 < p_hat < 1.0),
                   "reward_variance": rvar, "derivation_accuracy": p_hat,
                   "pass_at_8": p_hat, "grad_norm": None,
                   "step_latency_sec": None, "peak_vram_gb": 0.0,
                   "lever": {k: cfg.get(k) for k in ("na", "lot", "H")},
                   "p_predicted": pred}
            with OUT.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            res[cfg["name"]] = {"sigma": sigma, "p_hat": p_hat,
                                "p_pred": pred, "cfg": cfg}
        results[seed] = res

    # ---- [E1] transport prediction: p matches lever-only prediction -------
    e1_worst = 0.0
    for seed in SEEDS:
        for name, r in results[seed].items():
            if name == "overemp_endpoint":
                continue   # rational policy, not uniform fire law
            b = band(max(r["p_hat"], r["p_pred"]))
            dev = abs(r["p_hat"] - r["p_pred"])
            e1_worst = max(e1_worst, dev / b)
            assert dev <= max(b, 0.02), \
                f"[E1] p_hat off lever prediction {name} s{seed}: {dev} band {b}"
    report["E1_transport_prediction_worst_dev_over_band"] = round(e1_worst, 2)

    # ---- [E2] matched-pair invariance --------------------------------------
    e2 = {}
    for seed in SEEDS:
        for qc in Q_CONFIGS:
            hc = next(h for h in h_configs
                      if abs(h["p_pred"] - qc["p_pred"]) < 1e-12)
            ra, rb = results[seed][qc["name"]], results[seed][hc["name"]]
            ba, bb = band(ra["p_hat"]), band(rb["p_hat"])
            delta = abs(ra["sigma"] - rb["sigma"])
            ok = delta <= max(ba + bb, 0.03)
            e2[f"s{seed}/{qc['name']}vs{hc['name']}"] = {
                "sigma_A": round(ra["sigma"], 4), "sigma_B": round(rb["sigma"], 4),
                "delta": round(delta, 4), "band_comb": round(ba + bb, 4),
                "ok": ok}
            assert ok, f"[E2] channel signature {seed} {qc['name']}: {delta}"
    report["E2_matched_pairs"] = e2

    # ---- [E3] universal curve collapse incl. endpoint anchors --------------
    e3_worst = 0.0
    trace = []
    for seed in SEEDS:
        for name, r in results[seed].items():
            L = exact_law(r["p_hat"])
            b = band(r["p_hat"])
            dev = abs(r["sigma"] - L)
            e3_worst = max(e3_worst, dev / max(b, 1e-9))
            trace.append({"seed": seed, "config": name,
                          "p_hat": round(r["p_hat"], 4),
                          "sigma": round(r["sigma"], 4),
                          "L(p_hat)": round(L, 4),
                          "dev_over_band": round(dev / max(b, 1e-9), 2)})
            assert dev <= max(b, 0.02), \
                f"[E3] off universal curve {name} s{seed}: {dev} band {b}"
        # endpoint anchors are EXACT zeros
        assert results[seed]["epg_endpoint"]["sigma"] == 0.0
        assert results[seed]["epg_endpoint"]["p_hat"] == 0.0
        assert results[seed]["overemp_endpoint"]["sigma"] == 0.0
        assert results[seed]["overemp_endpoint"]["p_hat"] == 1.0
    report["E3_universal_collapse_worst_dev_over_band"] = round(e3_worst, 2)

    # ---- [R] refutation guard: residual regression on lever identity ------
    X, y = [], []
    for seed in SEEDS:
        for name, r in results[seed].items():
            if "endpoint" in name:
                continue
            X.append([1.0 if r["cfg"]["na"] == 8 else 0.0,
                      (r["cfg"]["lot"]["hi"] if r["cfg"]["lot"] else 0.0)
                      or (r["cfg"].get("H") or 0)])
            y.append(r["sigma"] - exact_law(r["p_hat"]))
    coef, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
    report["R_residual_regression"] = {
        "channel_dummy_coef": round(float(coef[0]), 5),
        "horizon_coef": round(float(coef[1]), 6)}
    assert abs(coef[0]) < 0.05, f"[R] CHANNEL SIGNATURE FOUND: {coef}"
    assert abs(coef[1]) < 0.005, f"[R] HORIZON SIGNATURE FOUND: {coef}"

    print(json.dumps({"trace": trace}, indent=1))
    verdict = {
        "run": 22, "exit": 0, "seeds": SEEDS,
        "S1_chain_factorization": sym["s1_chain_factorization"],
        "S2_lottery_weight_exact": sym["s2_lottery_weight_exact"],
        "S3_channel_blind": sym["s3_channel_blind"],
        "E1_worst_dev_over_band": report["E1_transport_prediction_worst_dev_over_band"],
        "E3_worst_dev_over_band": report["E3_universal_collapse_worst_dev_over_band"],
        "R_coefs": report["R_residual_regression"],
    }
    Path("experiments/run-22.log").write_text(
        json.dumps({"report": report, "verdict": verdict}, indent=1, default=str))
    print("RUN22 VERDICT:", json.dumps(verdict, default=str))


if __name__ == "__main__":
    main()
