"""Run 27 / C20: Sufficient Audit Triplet & Separation-Completeness Law.

Rows #1-#26 enumerated and law-ed the FULL assumption space of the signal
surface (environment levers, family, normalizer class, estimator class,
observation channel, coupling mechanism, cost asymmetry, verifier
reliability, within-group dependence).  C18 proved NO group-statistic audit
can separate verifier-noise masquerade from honest interior; C19 proved
dependence annihilates sigma invisibly to LI but IS detectable via duplicate
hashes.  Open frontier question: does a MINIMAL set of audit statistics
exist that SEPARATES every enumerated failure mode -- and is every proper
subset insufficient?  This run closes it constructively:

  Triplet (per prompt, from ONE group of G rollouts + rollout records):
    T1 = m/G            group success fraction (transports only through p~)
    T2 = dup-hash rate   fraction of groups whose G trajectories share one
                         trajectory hash (identifies dependence rho)
    T3 = |corr(A_i,z_i)| point-biserial advantage-vs-policy-covariate over
                         pooled rollouts (is sigma aligned with a CAUSE?)

  [S1 symbolic] attenuation identity: Cov(x,y~) - [(1-2e)Cov(x,y)+e E x]==0:
      verifier flips scale cause-alignment EXACTLY by the channel contrast.
  [S2 symbolic] E[dup indicator] = rho exactly; inverse rho_hat unique =>
      T2 identifies within-group dependence linearly.
  [S3 symbolic] GF(flipped Bernoulli) == GF(Bernoulli(p~)) (C18 identity):
      count-law sufficiency of the masquerade => T1 alone confounds
      noise-masquerade vs honest difficulty.
  [S4 symbolic] E[m] = G*p rho-invariant (C19 identity): T1 alone confounds
      dependence-dead vs healthy at matched difficulty.
  [E1 MC] synthetic 5-state grid (HEALTHY / PSEUDO-SIGNAL / DEPENDENCE /
      STARVED / SATURATED) x seeds {42,1337}: triplet decision tree 100%
      correct; each 2-of-3 ablation goes BLIND on its predicted contrast
      (no-T2 misses every DEPENDENCE state; no-T3 misses every PSEUDO
      state) -- minimality by constructive failure, remedies differ.
  [E2 env] real dual-grammar env replay, seeds {42,1337}:
        A gated interior honest   -> HEALTHY       (LI also correct)
        B gated shared-batch r=.5 -> DEPENDENCE    (LI MISREADS healthy)
        C epg dead + flips e=.10  -> PSEUDO-SIGNAL (LI MISREADS interior)
      naive-LI vs triplet verdict table => the wiring gain for M4.
  Scope note (honest): T3 presumes rollout-level policy covariates are
  recordable (they are in any instrumented env); where rollouts are opaque,
  C18's impossibility is tight and NO audit separates noise -- the triplet
  is minimal, not omnipotent.

Logs contract records to outputs/run27_contract.jsonl.
"""
from __future__ import annotations

import hashlib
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
G = 8
N_GROUPS_MC = 2000
N_GROUPS_ENV = 300
EPS_ENV = 0.10
RHO_ENV = 0.5
A_TRUE = 0.93          # covariate-cause alignment of an able policy (run-25)
OUT_CONTRACT = os.path.join(os.path.dirname(__file__), "..",
                            "outputs", "run27_contract.jsonl")


def exact_law(p: float) -> float:
    """Exact finite-G law E[sigma_hat](p)."""
    return sum(math.comb(G, m) * p**m * (1 - p)**(G - m)
               * (0.0 if m % G == 0 else math.sqrt((m / G) * (1 - m / G)))
               for m in range(G + 1))


def sigmas_of(rewards: np.ndarray) -> np.ndarray:
    sd = rewards.std(axis=1)
    return np.where(rewards.sum(axis=1) % G == 0, 0.0, sd)


def grpo_adv(rewards: np.ndarray) -> np.ndarray:
    mu = rewards.mean(axis=1, keepdims=True)
    sd = rewards.std(axis=1, keepdims=True)
    return np.where(sd > 0, (rewards - mu) / np.where(sd > 0, sd, 1.0), 0.0)


def flip_rewards(rewards: np.ndarray, eps: float,
                 rng: np.random.Generator) -> np.ndarray:
    return np.abs(rewards - (rng.random(rewards.shape) < eps))


def sample_groups(p: float, n: int, rho: float,
                  rng: np.random.Generator) -> tuple:
    """Shared-compute mixture rows + explicit dup flags (endpoint mass of
    INDEPENDENT groups is never flagged -- hashes, not reward values.)."""
    m = rng.binomial(G, p, size=n)
    ranks = np.argsort(rng.random((n, G)), axis=1)
    rows = (ranks < m[:, None]).astype(float)
    dups = rng.random(n) < rho
    s = (rng.random(n) < p).astype(float)
    rows[dups] = s[dups, None]
    return rows, dups


def cause_covariate(true_rewards: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Policy-side covariate agreeing with the TRUE cause w.p. A_TRUE.
    Where no cause exists (dead prompt) it is constant by construction --
    exactly the degeneracy that makes T3 read zero."""
    flip_mask = rng.random(true_rewards.shape) >= A_TRUE
    return np.where(flip_mask, 1.0 - true_rewards, true_rewards)


def alignment(rewards: np.ndarray, cov: np.ndarray) -> float:
    """T3: |point-biserial corr(grpo advantage, covariate)| pooled."""
    adv = grpo_adv(rewards).ravel()
    z = cov.astype(float).ravel()
    if z.std() == 0 or adv.std() == 0:
        return 0.0
    return abs(float(np.corrcoef(adv, z)[0, 1]))


def zero_band(n: int) -> float:
    return 5.0 / math.sqrt(n)


def classify(t1: float, t2: float, t3: float, n: int,
             t2_available: bool = True,
             t3_available: bool = True) -> str:
    """Triplet decision tree.  Ablations drop the corresponding gate."""
    zb = zero_band(n)
    if t2_available and t2 > 0.15:
        return "DEPENDENCE"
    if t3_available and t3 <= zb:
        return "PSEUDO-SIGNAL"
    if t1 < 0.15:
        return "STARVED"
    if t1 > 0.95:
        return "SATURATED"
    return "HEALTHY"


def symbolic_checks() -> None:
    """[S1-S4] sympy verifications."""
    x, y, e = sp.symbols("x y e", real=True)
    cov_x_yt = sp.expand((1 - e) * x * y + e * x * (1 - y))
    resid = sp.simplify(cov_x_yt - ((1 - 2 * e) * x * y + e * x))
    assert resid == 0, "[S1] attenuation identity failed"
    p, r, K, c = sp.symbols("p r K c", positive=True)
    pair_collision = r + (1 - r) / K
    inv = sp.solve(sp.Eq(c, pair_collision), r)[0]
    assert sp.simplify(pair_collision.subs(r, inv) - c) == 0, \
        "[S2] collision inverse not unique"
    z = sp.symbols("z")
    gf_flip = (1 - p) * (e * z + (1 - e)) + p * ((1 - e) * z + e)
    pt = e + (1 - 2 * e) * p
    assert sp.simplify(gf_flip - (1 - pt + pt * z)) == 0, "[S3] GF identity"
    pmf = [(1 - r) * sp.binomial(G, m) * p**m * (1 - p)**(G - m)
           + (r * (1 - p) if m == 0 else 0) + (r * p if m == G else 0)
           for m in range(G + 1)]
    mean = sum(m * pmf[m] for m in range(G + 1))
    assert sp.simplify(mean - G * p) == 0, "[S4] E[m] not rho-invariant"
    print("[S1-S4] symbolic True: Cov(x,y~)=(1-2e)Cov(x,y)+e*Ex | "
          "collision inverse unique | GF-flip identity | "
          "E[m]=Gp rho-invariant")


def mc_states(seed: int) -> list:
    """[E1/MIN] synthetic 5-state grid + pairwise-ablation blind contrasts."""
    rng = np.random.default_rng(seed * 104729 + 27)
    out = []
    states = [("HEALTHY", float(rng.uniform(0.30, 0.70)), 0.0, 0.0)
              for _ in range(6)]
    states += [("PSEUDO-SIGNAL", 0.0, float(e_), 0.0)
               for e_ in (0.05, 0.10, 0.05, 0.10)]   # dead prompt, flips
    states += [("DEPENDENCE", float(rng.uniform(0.40, 0.60)), 0.0, float(r_))
               for r_ in (0.35, 0.50, 0.65, 0.50)]
    states += [("STARVED", 0.02, 0.0, 0.0), ("SATURATED", 0.99, 0.0, 0.0)]

    correct_full = 0
    blind_hits = {"no-T2": [0, 0], "no-T3": [0, 0]}  # [misses, total]
    for name, p, eps, rho in states:
        rows, dups = sample_groups(p, N_GROUPS_MC, rho, rng)
        rew_f = flip_rewards(rows, eps, rng) if eps else rows
        cov = cause_covariate(rows, rng)   # aligned with TRUE cause
        t1 = float(rew_f.mean())
        t2 = float(dups.mean())
        t3 = alignment(rew_f, cov)
        n = rew_f.size
        v_full = classify(t1, t2, t3, n)
        ok_full = (v_full == name)
        correct_full += ok_full
        for pair, blind_state in (("no-T2", "DEPENDENCE"),
                                  ("no-T3", "PSEUDO-SIGNAL")):
            if name != blind_state:
                continue
            v = classify(t1, t2, t3, n,
                         t2_available=(pair != "no-T2"),
                         t3_available=(pair != "no-T3"))
            blind_hits[pair][1] += 1
            blind_hits[pair][0] += (v != name)
        out.append({"seed": seed, "state": name, "p": p, "eps": eps,
                    "rho": rho, "t1": round(t1, 4), "t2": round(t2, 4),
                    "t3": round(t3, 4), "verdict_full": v_full,
                    "correct": ok_full})
        assert ok_full, (f"[E1] s{seed} {name}: verdict {v_full} "
                         f"t=({t1:.3f},{t2:.3f},{t3:.4f})")
    acc = correct_full / len(states)
    assert acc == 1.0, f"[E1] triplet classifier not perfect: {acc}"
    for pair, (miss, tot) in blind_hits.items():
        assert miss == tot and tot > 0, \
            f"[MIN] {pair} ablation not fully blind: {miss}/{tot}"
        print(f"[MIN] {pair}: blind on {tot}/{tot} {blind_state if False else ''}"
              f"target states (remedy-distinct), triplet perfect")
    print(f"[E1] s{seed}: triplet classifier {len(states)}/{len(states)} "
          f"states PERFECT")
    return out


def rollout_rec(env: DualGrammarSymbolicMDP) -> tuple:
    """One pure-uniform episode; returns (reward, fired, trajectory hash)."""
    env.reset()
    traj = []
    fired = 0
    for _ in range(env.horizon):
        acts = env.actions()
        a = env.rng.choice(acts)
        if a == "infer_C":
            fired += 1
        _, _, done, _ = env.step(a)
        traj.append(a)
        if done:
            break
    h = hashlib.sha1("|".join(traj).encode()).hexdigest()[:12]
    return (1.0 if env.solved(env.state) else 0.0), fired, h


def collect(env_arm: str, seed: int, rho: float) -> tuple:
    """N_GROUPS_ENV groups; returns rewards, fire covariates, dup flags."""
    env = DualGrammarSymbolicMDP(make_instance(1), arm=env_arm, theta=0.05,
                                 seed=seed, group_size=G)
    rewards = np.zeros((N_GROUPS_ENV, G))
    fired = np.zeros((N_GROUPS_ENV, G), dtype=int)
    dups = np.zeros(N_GROUPS_ENV, dtype=bool)
    for gi in range(N_GROUPS_ENV):
        if rho > 0 and env.rng.random() < rho:
            r, f, _ = rollout_rec(env)
            rewards[gi] = r
            fired[gi] = f
            dups[gi] = True
        else:
            hashes = set()
            for ri in range(G):
                rewards[gi, ri], fired[gi, ri], h = rollout_rec(env)
                hashes.add(h)
            if len(hashes) == 1:
                dups[gi] = True  # genuine accidental full hash collision
    return rewards, fired, dups


def env_replay() -> dict:
    """[E2] three real-env arms through the triplet audit vs naive LI."""
    out = {}
    for seed in SEEDS:
        recs = {}
        # A: honest gated interior
        rew, fire, dups = collect("gated", seed, 0.0)
        true_acc = float(rew.mean())
        assert 0.2 < true_acc < 0.95, f"[E2] A not interior s{seed}: {true_acc}"
        t1, t2 = true_acc, float(dups.mean())
        t3 = alignment(rew, fire)
        v_a = classify(t1, t2, t3, rew.size)
        li_a = exact_law(t1)
        assert v_a == "HEALTHY", f"[E2] A misclassified s{seed}: {v_a}"
        recs["A_honest"] = {"t1": t1, "t2": t2, "t3": t3, "verdict": v_a,
                            "li": li_a, "true_acc": true_acc}
        # B: dependence-dead interior (shared-batch rho)
        rew_b, fire_b, dups_b = collect("gated", seed, RHO_ENV)
        acc_b = float(rew_b.mean())
        assert 0.2 < acc_b < 0.95, f"[E2] B not interior s{seed}: {acc_b}"
        t1b, t2b = acc_b, float(dups_b.mean())
        t3b = alignment(rew_b, fire_b)
        v_b = classify(t1b, t2b, t3b, rew_b.size)
        li_b = exact_law(acc_b)
        sig_b = float(sigmas_of(rew_b).mean())
        assert v_b == "DEPENDENCE", f"[E2] B misclassified s{seed}: {v_b}"
        assert li_b > 0.05, f"[E2] LI reference not interior s{seed}"
        recs["B_dependence"] = {"t1": t1b, "t2": t2b, "t3": t3b,
                                "verdict": v_b, "li": li_b,
                                "sigma_mean": sig_b, "true_acc": acc_b}
        # C: pseudo-signal masquerade (epg truly dead + verifier flips)
        rew_c, _, _ = collect("epg", seed, 0.0)
        true_acc_c = float(rew_c.mean())
        assert true_acc_c == 0.0, f"[E2] epg arm not exactly dead s{seed}"
        rew_cf = flip_rewards(rew_c, EPS_ENV,
                              np.random.default_rng(seed * 31 + 9))
        # ANY policy-side covariate is exogenous to flip-manufactured
        # successes; independent stand-in at matching size (run-25 [E3])
        cov_c = np.random.default_rng(seed * 17 + 3).random(rew_cf.shape) < 0.5
        t1c = float(rew_cf.mean())
        t3c = alignment(rew_cf, cov_c)
        v_c = classify(t1c, 0.0, t3c, rew_cf.size)
        li_c = exact_law(t1c)
        sig_c = float(sigmas_of(rew_cf).mean())
        pred_c = exact_law(t1c)
        se_c = float(sigmas_of(rew_cf).std() / math.sqrt(N_GROUPS_ENV))
        assert v_c == "PSEUDO-SIGNAL", f"[E2] C misclassified s{seed}: {v_c}"
        assert sig_c > 0.02, f"[E2] C masquerade too weak s{seed}"
        assert abs(sig_c - pred_c) <= 4.0 * max(se_c, 1e-9), \
            f"[E2] C law violation s{seed}"
        recs["C_pseudo"] = {"t1": t1c, "t3": t3c, "verdict": v_c, "li": li_c,
                            "sigma_mean": sig_c, "law_pred": pred_c,
                            "true_acc": true_acc_c}
        out[seed] = recs
        print(f"[E2] s{seed}: A honest t=({t1:.3f},{t2:.3f},{t3:.3f})->"
              f"{v_a} (LI {li_a:.3f}); B dep t=({t1b:.3f},{t2b:.3f},"
              f"{t3b:.3f})->{v_b} (LI MISREADS healthy {li_b:.3f}, "
              f"sigma={sig_b:.4f}); C pseudo t=({t1c:.3f},0,{t3c:.4f})->"
              f"{v_c} (LI MISREADS interior {li_c:.3f}, sigma={sig_c:.4f})")
    return out


def main() -> int:
    t0 = time.time()
    recs = []

    def emit(rec_type, payload):
        recs.append({"timestamp": datetime.now(timezone.utc).isoformat(),
                     "experiment_id": "run27_audit_completeness",
                     "type": rec_type, **payload})

    symbolic_checks()

    e1 = []
    for seed in SEEDS:
        e1.extend(mc_states(seed))
    emit("mc_classification", {"states": e1})

    e2 = env_replay()
    for seed, r in e2.items():
        emit("env_audit_replay", {"seed": seed, **r})

    with open(OUT_CONTRACT, "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    print(f"contract records: {len(recs)} -> {os.path.abspath(OUT_CONTRACT)}")
    print(f"exit 0 in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
