"""Run 24 / C17: Normalizer-Class Transport of the Signal Surface.

Every prior row (#1-#23) assumed GRPO's within-group-std normalization. This
run promotes the ADVANTAGE NORMALIZER to a free variable and proves+verifies:

  [A1 symbolic] RLOO == G/(G-1) * (centered)  => positive rescaling of the
      unnormalized head => policy-gradient-identical => the normalizer class
      has exactly TWO PG-distinct elements: sigma-normalized (GRPO) and
      centered-unnormalized {Dr.GRPO-style, RLOO}.
  [A1b symbolic] E[(m/G)(1-m/G)] = p(1-p)(G-1)/G under m~Bin(G,p).
  [A2 MC] Exact per-head gradient-energy laws (isotropic tangent features z,
      g = (1/G) sum_i A_i z_i):
        GRPO (uncond):  E||g||^2 = (1-D(p)) * v_z/G           -> CLIFF
        DR   (uncond):  E||g||^2 = v_z/G * p(1-p)(G-1)/G      -> DECAY
      tracked on a 21-point p-grid, G in {4,8}.
  [A3] ENDPOINT ANNIHILATION IS CLASS-UNIVERSAL: every centered head emits
      A == 0 exactly on degenerate groups (m in {0,G}) -> energies exactly 0.
  [D1 env] CRN transport through the real dual-grammar env (epg p=0 /
      q_fire ladder interior->near-endpoint / over_empowered p=1): per-head
      energies track the laws within 4*SE; sandwich green for ALL heads.
  [D2 geometry] cliff-vs-decay: ratio rho(p)=E_grpo/E_dr rises toward the
      endpoint ladder end while GRPO's conditional-on-live energy stays flat
      (amplification plateau = pseudo-signal channel, cf. run-2).

Logs contract records to outputs/run24_contract.jsonl.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.envs.symbolic_mdp import DualGrammarSymbolicMDP, make_instance  # noqa: E402

SEEDS = [42, 1337]
G_LIST = [4, 8]
N_GROUPS_MC = 40000
N_GROUPS_ENV = 220
N_Z = 8
Z_DIM = 16
Q_FIRE_LADDER = [0.0, 0.35, 0.7, 0.92]
OUT_CONTRACT = os.path.join(os.path.dirname(__file__), "..",
                            "outputs", "run24_contract.jsonl")


def adv_heads(rewards: np.ndarray) -> dict:
    """Three normalizer heads on one reward group.

    Purpose : Compute per-head advantage vectors under GRPO (sigma-normalized),
              DR (centered-unnormalized) and RLOO (leave-one-out).
    Inputs  : rewards shape (G,), binary.
    Outputs : dict head -> advantage vector (exact zeros on degenerate groups).
    """
    G = len(rewards)
    mu = rewards.mean()
    sd = rewards.std()  # population std, matches env collect_group semantics
    if sd == 0.0:
        return {"grpo": np.zeros(G), "dr": np.zeros(G), "rloo": np.zeros(G)}
    cent = rewards - mu
    loo = rewards - (rewards.sum() - rewards) / (G - 1)
    return {"grpo": cent / sd, "dr": cent, "rloo": loo}


def group_energy(adv: np.ndarray, z: np.ndarray) -> float:
    """Diagnostic gradient energy ||g||^2 for g=(1/G) sum A_i z_i."""
    g = (adv[:, None] * z).sum(axis=0) / len(adv)
    return float(g @ g)


def exact_laws(p: float, G: int, vz: float) -> dict:
    """Derived per-head unconditional gradient-energy laws."""
    D = p ** G + (1 - p) ** G
    return {"grpo": (1.0 - D) * vz / G,
            "dr": vz / G * p * (1 - p) * (G - 1) / G,
            "rloo": vz / G * (G / (G - 1)) ** 2 * p * (1 - p) * (G - 1) / G}


def se_of_mean(xs: np.ndarray) -> float:
    return float(np.std(xs) / math.sqrt(len(xs))) if len(xs) > 1 else 0.0


def symbolic_checks() -> None:
    """[A1/A1b] sympy verifications (assert-based)."""
    for G in G_LIST:
        r = sp.symbols(f"r0:{G}")
        mu = sp.Rational(1, G) * sum(r)
        i = 0
        rloo = r[i] - (sum(r) - r[i]) / (G - 1)
        assert sp.simplify(rloo - sp.Rational(G, G - 1) * (r[i] - mu)) == 0, \
            f"RLOO scaling identity failed at G={G}"
    pp = sp.Symbol("p", positive=True)
    GG = 8
    mom = sum(sp.binomial(GG, m) * pp**m * (1 - pp)**(GG - m)
              * ((sp.Rational(m, GG)) * (1 - sp.Rational(m, GG)))
              for m in range(GG + 1))
    assert sp.simplify(mom - pp * (1 - pp) * sp.Rational(GG - 1, GG)) == 0, \
        "binomial second-moment identity failed"
    print("[A1] symbolic: RLOO == G/(G-1)*(centered) for G in "
          f"{G_LIST}; binomial moment identity == 0  -> True")


def mc_law_tracking(rng: np.random.Generator) -> dict:
    """[A2/A3] pure-binomial verification of the exact energy laws."""
    out = {}
    for G in G_LIST:
        worst = 0.0
        for p in np.linspace(0.0, 1.0, 21):
            m = rng.binomial(G, p, size=N_GROUPS_MC)
            # exact placement: exactly m ones per group via random permutation
            ranks = np.argsort(rng.random((N_GROUPS_MC, G)), axis=1)
            rewards = (ranks < m[:, None]).astype(float)
            z = rng.standard_normal((N_GROUPS_MC, N_Z, G, Z_DIM)) \
                / math.sqrt(Z_DIM)
            for head in ("grpo", "dr"):
                ens = []
                for k in range(N_GROUPS_MC):
                    a = adv_heads(rewards[k])[head]
                    e = [group_energy(a, z[k, j]) for j in range(N_Z)]
                    ens.append(float(np.mean(e)))
                ens = np.array(ens)
                # law evaluated at the REALIZED operating point (binomial
                # sampling moves p_hat off nominal p by up to ~2/sqrt(N))
                p_hat_realized = float(rewards.sum() / (N_GROUPS_MC * G))
                pred = exact_laws(p_hat_realized, G, 1.0)[head]
                se = se_of_mean(ens)
                dev = abs(ens.mean() - pred)
                tol = max(4.0 * se, 1e-12)
                worst = max(worst, dev / tol)
                assert dev <= tol, \
                    f"[A2] law violation G={G} p={p:.2f} {head}: " \
                    f"obs={ens.mean():.6f} pred={pred:.6f} tol={tol:.2e}"
                if p in (0.0, 1.0):
                    assert ens.max() == 0.0, \
                        f"[A3] endpoint not exact G={G} p={p} {head}"
        out[G] = worst
    print(f"[A2/A3] MC law tracking worst dev/tol per G: "
          f"{ {g: round(v, 3) for g, v in out.items()} }; endpoints exact 0")
    return out


def rollout_rec(env: DualGrammarSymbolicMDP, q_fire: float) -> tuple:
    """One episode recording actions; q_fire biases rational solver use."""
    env.reset()
    traj = []
    for _ in range(env.horizon):
        acts = env.actions()
        if q_fire is not None and "infer_C" in acts and \
                env.rng.random() < q_fire:
            a = "infer_C"
        else:
            a = env.rng.choice(acts)
        _, _, done, _ = env.step(a)
        traj.append(a)
        if done:
            break
    return 1.0 if env.solved(env.state) else 0.0, traj


def run_config(inst, arm: str, theta: float, q_fire, seed: int,
               rng_z: np.random.Generator) -> dict:
    """[D1] collect env groups once (CRN across heads), evaluate all heads."""
    env = DualGrammarSymbolicMDP(inst, arm=arm, theta=theta, seed=seed,
                                 group_size=8)
    groups, accs = [], []
    for _ in range(N_GROUPS_ENV):
        r, _ = zip(*[rollout_rec(env, q_fire) for _ in range(8)])
        groups.append(np.array(r, dtype=float))
        accs.append(float(np.mean(r)))
    p_hat = float(np.mean([g.mean() for g in groups]))
    res = {}
    for head in ("grpo", "dr", "rloo"):
        ens, cond = [], []
        for gr in groups:
            a = adv_heads(gr)[head]
            e = []
            for _ in range(N_Z):
                z = rng_z.standard_normal((8, Z_DIM)) / math.sqrt(Z_DIM)
                e.append(group_energy(a, z))
            ens.append(float(np.mean(e)))
            if a.std() > 0:
                cond.append(np.mean(e))
        ens = np.array(ens)
        res[head] = {"energy": float(ens.mean()), "se": se_of_mean(ens),
                     "cond_energy": float(np.mean(cond)) if cond else 0.0}
        assert ens.max() == 0.0 if p_hat in (0.0, 1.0) else True
    if p_hat == 0.0 or p_hat == 1.0:
        for head in res:
            assert res[head]["energy"] == 0.0, \
                f"[D1] endpoint not exact {arm} {head}"
    return {"arm": arm, "q_fire": q_fire, "p_hat": p_hat,
            "acc": float(np.mean(accs)), "heads": res}


def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng(20260826)
    recs = []

    def emit(rec_type, payload):
        rec = {"timestamp": datetime.now(timezone.utc).isoformat(),
               "experiment_id": "run24_estimator_transport",
               "type": rec_type, **payload}
        recs.append(rec)

    symbolic_checks()

    mc_worst = mc_law_tracking(rng)
    emit("mc_law", {"mc_worst_dev_tol": mc_worst})

    inst = make_instance(1)
    results = {}
    for seed in SEEDS:
        rng_z = np.random.default_rng(seed * 7919)
        cfg_out = []
        # endpoint anchors (over_empowered needs explicit rational firing:
        # the rational solver policy lives in env.rollout(), not in the
        # action-recording rollout_rec, so pass q_fire=1.0)
        for arm, qf in (("epg", None), ("over_empowered", 1.0)):
            r = run_config(inst, arm, 0.05, qf, seed, rng_z)
            cfg_out.append(r)
            emit("env_config", {"seed": seed, **{k: r[k] for k in
                 ("arm", "q_fire", "p_hat", "acc")},
                 **{h: r["heads"][h]["energy"] for h in r["heads"]}})
        # q_fire ladder on gated arm
        for qf in Q_FIRE_LADDER:
            r = run_config(inst, "gated", 0.05, qf, seed, rng_z)
            cfg_out.append(r)
            emit("env_config", {"seed": seed, **{k: r[k] for k in
                 ("arm", "q_fire", "p_hat", "acc")},
                 **{h: round(r["heads"][h]["energy"], 6) for h in r["heads"]},
                 "p_hat_se": None})
        results[seed] = cfg_out

    # [D1] law tracking + [D2] geometry assertions
    for seed in SEEDS:
        ratios = []
        conds = []
        for r in results[seed]:
            p = r["p_hat"]
            if 0.0 < p < 1.0:
                for head in ("grpo", "dr", "rloo"):
                    pred = exact_laws(p, 8, 1.0)[head]
                    obs = r["heads"][head]["energy"]
                    se = max(r["heads"][head]["se"], 1e-12)
                    assert abs(obs - pred) <= 4.0 * se, \
                        f"[D1] env law violation seed={seed} {r['arm']} " \
                        f"q={r['q_fire']} {head}: obs={obs:.5f} " \
                        f"pred={pred:.5f} tol={4*se:.2e}"
                ratios.append(
                    (p, r["heads"]["grpo"]["energy"]
                     / max(r["heads"]["dr"]["energy"], 1e-300),
                     r["q_fire"]))
                conds.append(r["heads"]["grpo"]["cond_energy"])
        ratios.sort(key=lambda t: t[0])
        # cliff-vs-decay signature: amplification ratio grows toward endpoint
        assert ratios[-1][1] > ratios[0][1], \
            f"[D2] amplification ratio not rising toward endpoint {ratios}"
        # GRPO plateau: conditional-on-live energy flat across the ladder
        c = np.array(conds)
        assert (c.max() - c.min()) / c.mean() < 0.15, \
            f"[D2] GRPO conditional plateau spread too wide: {c}"
        print(f"[D1/D2] seed {seed}: law tracking green on "
              f"{len(ratios)} interior configs; rho grpo/dr "
              f"{ratios[0][1]:.2f}->{ratios[-1][1]:.2f} rising toward "
              f"p_hat={ratios[-1][0]:.3f}; GRPO cond plateau "
              f"spread={(c.max()-c.min())/c.mean():.3f}")

    with open(OUT_CONTRACT, "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    print(f"contract records: {len(recs)} -> {os.path.abspath(OUT_CONTRACT)}")
    print(f"exit 0 in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
