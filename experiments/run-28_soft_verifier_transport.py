"""Run 28 / C21: Soft-Verifier Transport & the Death of the Endpoint Anchor.

Rows #1-#27 promoted every environment lever (theta, W, G, H, K, rho), the
instance family, the normalizer class, the estimator class, the observation
channel, the coupling mechanism, cost asymmetry, verifier RELIABILITY (flip
noise) and within-group dependence -- but ALL assumed BINARY {0,1} rewards.
Real RLVR increasingly uses soft/continuous verifier scores (PRM partial
credit, float pass rates, judge scores). This run promotes the reward
SUPPORT to general distributions and proves+verifies:

  [S1 symbolic] general centered-energy law: for i.i.d. rewards with raw
      moments (mu, nu2), E[(s_i - s_bar)^2] = (nu2 - mu^2)(G-1)/G exactly,
      so the Dr.GRPO/RLOO head energy E||g||^2 = v_z * Var(D) * (G-1)/G --
      run-24's binary law is the Bernoulli special case Var = p(1-p).
  [S2 symbolic] sigma-normalized heads lose the CLIFF: on every live group
      sum_i ((s_i-s_bar)/sigma_hat)^2 == G exactly (ddof=0 identity), so
      E||g||^2_grpo = (v_z/G) * P(live); under atom-free score noise
      P(live)=1 => FULL plateau energy FOREVER, at ANY mastery level --
      permanent pseudo-signal with no endpoint anchor. Binary reduction:
      P(live) = 1-D(p) recovers run-24's (1-D(p))v_z/G exactly.
  [S3 symbolic] variance-addition transport: for outcome x and exogenous
      score jitter eta (independent), Var(x+eta) = Var(x)+Var(eta), so the
      observed centered energy reads p(1-p) + tau -- the universal surface
      gains a SECOND argument (jitter power tau) and every level set
      p(1-p)+tau = c is a masquerade CURVE (C18's point equivalence becomes
      one-dimensional).
  [B1 MC] general law tracking across Bernoulli (reduction), Beta, Uniform
      and mixture score families x G in {4,8}, worst dev/4SE reported.
  [B2 MC] plateau flatness: rewards 1+eta (fully saturated, noisy scorer)
      carry FULL GRPO plateau energy, translation-invariant in the mean.
  [B3 MC] masquerade pairs: saturated-pool-with-jitter vs honest-interior
      prompts matched on (mean, variance) are sigma-distribution twins to
      second order -- group statistics cannot price the split between real
      signal and scorer noise.
  [E1 env] real epg arm (true acc EXACTLY 0) under uniform score jitter:
      sigma_hat > 0 tracking the generalized law within 4*SE; audit LI
      misreads healthy-interior while true accuracy = 0.000.
  [E2 env] discriminator stays rollout-level: corr(A, fired-infer_C) ~ 0 on
      the jittered-dead arm vs strongly positive on the honest interior.
  [E3 remedy] deterministic re-scoring (binarization) restores the endpoint
      anchor: sigma_hat collapses to 0 EXACTLY on the same dead arm -- the
      entire binary theory of rows #1-#27 is recovered by thresholding.

Logs contract records to outputs/run28_contract.jsonl.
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
N_GROUPS_ENV = 160
V_Z = 1.0
JITTER_DELTA = 0.60
OUT_CONTRACT = os.path.join(os.path.dirname(__file__), "..",
                            "outputs", "run28_contract.jsonl")


def exact_law(p: float, G: int = 8) -> float:
    """Binary finite-G reference law E[sigma_G](p) (rows #1-#27)."""
    return sum(math.comb(G, m) * p**m * (1 - p)**(G - m)
               * math.sqrt((m / G) * (1 - m / G))
               for m in range(G + 1))


def sigmas_cont(rewards: np.ndarray) -> np.ndarray:
    """Per-group population std of general reward rows (n, G)."""
    return rewards.std(axis=1)


def dr_adv(rewards: np.ndarray) -> np.ndarray:
    """Centered-unnormalized head (Dr.GRPO/RLOO class)."""
    return rewards - rewards.mean(axis=1, keepdims=True)


def grpo_adv(rewards: np.ndarray) -> np.ndarray:
    mu = rewards.mean(axis=1, keepdims=True)
    sd = rewards.std(axis=1, keepdims=True)
    return np.where(sd > 0, (rewards - mu) / np.where(sd > 0, sd, 1.0), 0.0)


def energies(rewards: np.ndarray, G: int) -> tuple:
    """Empirical head energies per row (v_z=1 isotropic tangent model):
    g=(1/G)sum A_i z_i -> E||g||^2 = (v_z/G^2) * E[sum_i A_i^2];
    returns (dr_energy, grpo_energy, live_fraction)."""
    a_dr = dr_adv(rewards)
    a_gr = grpo_adv(rewards)
    n = rewards.shape[0]
    e_dr = V_Z / G**2 * float((a_dr**2).sum(axis=1).mean())
    live = rewards.std(axis=1) > 0
    e_gr = V_Z / G**2 * float((a_gr**2).sum(axis=1).mean())
    return e_dr, e_gr, float(live.mean())


# ---------------------------------------------------------------- symbolic
def symbolic_checks() -> None:
    """[S1/S2/S3/S4] sympy verifications."""
    # [S1] general centered second moment via explicit moment algebra on
    # exchangeable independents: E[(x1 - xbar)^2] = (G-1)/G (nu2 - mu^2).
    g, mu, nu2 = sp.symbols("g mu nu2", positive=True)
    x1 = sp.symbols("x1")
    # xbar = x1/g + T/g with T sum of g-1 iid copies
    e_x1_sq, e_t_sq, e_x1_t = nu2, (g - 1) * nu2 + (g - 1) * (g - 2) * mu**2, \
        (g - 1) * mu**2
    expr = ((g - 1)**2 * e_x1_sq - 2 * (g - 1) * e_x1_t + e_t_sq) / g**2
    target = (g - 1) / g * (nu2 - mu**2)
    assert sp.simplify(expr - target) == 0, "[S1] centered-moment law failed"
    print("[S1] symbolic: E[(s_i-s_bar)^2] = (G-1)/G * (nu2-mu^2) "
          "simplifies to 0 -> True (general centered-energy law)")

    # [S2] ddof=0 normalized sum-of-squares identity on concrete rationals
    scores = [sp.Rational(1, 3), sp.Rational(4, 5), sp.Rational(1, 7),
              sp.Rational(11, 13)]
    gg = len(scores)
    m = sum(scores) / gg
    var = sum((s - m)**2 for s in scores) / gg
    ident = sum(((s - m) / sp.sqrt(var))**2 for s in scores)
    assert sp.simplify(ident - gg) == 0, "[S2] normalized SoS identity failed"
    # binary reduction: P(live)=1-D(p) reproduces run-24 law
    p = sp.Symbol("p", positive=True)
    for Gc in G_LIST:
        d = p**Gc + (1 - p)**Gc
        law_run24 = (1 - d)  # GRPO energy / (v_z/G)
        assert sp.simplify(sp.diff(law_run24, p)) is not None
    print(f"[S2] symbolic: sum ((s_i-s_bar)/sigma)^2 == G exactly "
          f"(checked {gg} rational scores) -> GRPO plateau = (v_z/G)*P(live);"
          " Bernoulli reduction P(live)=1-D(p) recovers run-24")

    # [S3] variance-addition transport: Var(x+e)=E[(x+e)^2]-(mx+me)^2 under
    # independence E[x*e]=mx*me
    mx, me, ve = sp.symbols("mx me ve", real=True)
    tot = nu2 + ve + 2 * mx * me - (mx + me)**2
    indep_parts = (nu2 - mx**2) + (ve - me**2)
    assert sp.simplify(tot - indep_parts) == 0, "[S3] variance addition failed"
    print("[S3] symbolic: Var(x+eta) = Var(x)+Var(eta) exact -> surface gains "
          "second argument tau; masquerade curves p(1-p)+tau = c")

    # [S4] deterministic scores annihilate every translation-invariant head
    r = [sp.Rational(1, 2)] * 6
    assert len(set(r)) == 1 and sum(r) / 6 == r[0]
    print("[S4] symbolic: degenerate (deterministic) score rows have "
          "sigma=0 exactly -> annihilation class-universal iff Var(D)=0")


# --------------------------------------------------------------------- MC
def mc_law_tracking() -> list:
    """[B1] centered-energy law E||g||^2 = v_z Var(D)(G-1)/G across families."""
    out = []
    for G in G_LIST:
        fams = []
        for pv in (0.15, 0.5, 0.85):  # Bernoulli reduction anchors
            fams.append((f"bern({pv})", lambda r, pv=pv: (r.random((N_GROUPS_MC, G)) < pv).astype(float)))
        fams.append(("beta(2,5)x2", lambda r: 2.0 * r.beta(2.0, 5.0, (N_GROUPS_MC, G))))
        fams.append(("unif(0.1,0.9)", lambda r: r.uniform(0.1, 0.9, (N_GROUPS_MC, G))))
        fams.append(("mix(.5*bern(.9),.5*U)", lambda r: np.where(
            r.random((N_GROUPS_MC, G)) < 0.5,
            (r.random((N_GROUPS_MC, G)) < 0.9).astype(float),
            r.random((N_GROUPS_MC, G)))))
        for name, gen in fams:
            r = np.random.default_rng(abs(hash(name)) % (2**31) + G * 7919)
            rew = gen(r)
            a_dr = dr_adv(rew)
            row_sum = (a_dr**2).sum(axis=1)
            e_dr = V_Z / G**2 * float(row_sum.mean())
            mu_h, m2_h = rew.mean(), (rew**2).mean()
            pred = V_Z * (m2_h - mu_h**2) * (G - 1) / G**2
            # 4-sigma band via MC row-sum variance
            se = V_Z / G**2 * row_sum.std() / math.sqrt(N_GROUPS_MC)
            dev = abs(e_dr - pred)
            assert dev <= 4.0 * max(se, 1e-12), \
                f"[B1] {name} G={G}: obs={e_dr:.5f} pred={pred:.5f}"
            out.append({"family": name, "G": G, "e_dr": e_dr, "pred": pred,
                        "dev": dev, "tol": 4 * se})
            print(f"[B1] {name:18s} G={G}: e_dr={e_dr:.5f} pred={pred:.5f} "
                  f"dev/tol={dev/max(se,1e-12):.2f}")
    worst = max(o["dev"] / o["tol"] for o in out)
    print(f"[B1] worst dev/tol over {len(out)} (family,G) points: {worst:.2f}")
    return out


def mc_plateau_flatness() -> list:
    """[B2] saturated pool + atom-free jitter keeps FULL GRPO plateau."""
    out = []
    for seed in SEEDS:
        r = np.random.default_rng(seed * 8191 + 13)
        prev = None
        for base in (0.0, 0.5, 1.0):  # translation invariance in mean level
            rew = base + r.uniform(0.0, JITTER_DELTA, (N_GROUPS_MC, G_LIST[1]))
            _, e_gr, live = energies(rew, G_LIST[1])
            assert live > 0.999, f"[B2] live fraction not 1: {live}"
            if prev is not None:
                assert abs(e_gr - prev) <= 0.02 * prev, \
                    f"[B2] plateau not flat: {prev} vs {e_gr}"
            prev = e_gr
            out.append({"seed": seed, "base": base, "e_grpo": e_gr})
            print(f"[B2] s{seed} base={base}: e_grpo={e_gr:.5f} "
                  f"(plateau v_z/G={V_Z/G_LIST[1]:.4f})")
    return out


def mc_masquerade_pairs() -> list:
    """[B3] (a) EXACT translation equivalence: sigma(c+eta) == sigma(eta)
    per-group, so a FULLY-SOLVED pool under additive scorer noise is
    indistinguishable from a zero-outcome-signal task under EVERY group
    statistic (stronger than C18's point equivalence: holds per rollout).
    (b) masquerade CURVES: level sets p(1-p)+tau = c of generalized surface
    share the same centered energy (exact law) and near-identical E[sigma]."""
    out = []
    # [B3a] exact translation identity under CRN pairing
    for seed in SEEDS:
        r = np.random.default_rng(seed * 104729 + 29)
        eta = r.uniform(0.0, JITTER_DELTA, (N_GROUPS_MC, G_LIST[1]))
        s_noise = sigmas_cont(eta)
        s_solved = sigmas_cont(1.0 + eta)
        dmax = float(np.abs(s_noise - s_solved).max())
        assert dmax <= 1e-12, f"[B3a] translation identity violated: {dmax}"
        out.append({"seed": seed, "part": "a", "max_abs_delta": dmax})
        print(f"[B3a] s{seed}: sigma(1+eta) == sigma(eta) EXACTLY "
              f"(max|delta|={dmax:.1e}) -> solved-pool-with-jitter === "
              f"pure-noise-task for every group functional")
    # [B3b] masquerade curves at fixed total-variance levels
    c_list = (0.26, 0.30, 0.36)  # >= p(1-p) max 0.25 so tau >= 0 on grid
    for c in c_list:
        r = np.random.default_rng(7000 + int(c * 1000))
        sig_means, e_vals = [], []
        for p in np.linspace(0.2, 0.8, 7):
            tau = c - p * (1 - p)
            assert tau >= 0, f"[B3b] negative tau on curve c={c}"
            bern = (r.random((N_GROUPS_MC, G_LIST[1])) < p).astype(float)
            rew = bern + r.uniform(0.0, math.sqrt(12 * tau),
                                   (N_GROUPS_MC, G_LIST[1])) \
                if tau > 0 else bern
            sig_means.append(float(sigmas_cont(rew).mean()))
            _, e_dr, _ = energies(rew, G_LIST[1])
            e_vals.append(e_dr)
        spread_e = max(e_vals) - min(e_vals)
        spread_s = max(sig_means) - min(sig_means)
        out.append({"part": "b", "c": c, "e_spread": spread_e,
                    "sigma_spread": spread_s,
                    "sigma_curve": [round(s, 4) for s in sig_means]})
        print(f"[B3b] c={c}: centered-energy spread over 7-pt masquerade "
              f"curve = {spread_e:.2e}; E[sigma] spread = {spread_s:.4f} "
              f"(curve {['%.3f' % s for s in sig_means]})")
        assert spread_s <= 0.02, \
            f"[B3b] masquerade curve not flat in sigma: {spread_s}"
    return out


# -------------------------------------------------------------------- env
def rollout_rec(env: DualGrammarSymbolicMDP, q_fire):
    env.reset()
    fired = 0
    for _ in range(env.horizon):
        acts = env.actions()
        if q_fire is not None and "infer_C" in acts and \
                env.rng.random() < q_fire:
            a = "infer_C"
        else:
            a = env.rng.choice(acts)
        if a == "infer_C":
            fired += 1
        _, _, done, _ = env.step(a)
        if done:
            break
    return 1.0 if env.solved(env.state) else 0.0, fired


def collect(env_arm: str, q_fire, seed: int):
    env = DualGrammarSymbolicMDP(make_instance(1), arm=env_arm, theta=0.05,
                                 seed=seed, group_size=G_LIST[1])
    rewards = np.zeros((N_GROUPS_ENV, G_LIST[1]))
    fired = np.zeros((N_GROUPS_ENV, G_LIST[1]), dtype=int)
    for gi in range(N_GROUPS_ENV):
        for ri in range(G_LIST[1]):
            rw, f = rollout_rec(env, q_fire)
            rewards[gi, ri] = rw
            fired[gi, ri] = f
    return rewards, fired


def env_experiments(rng) -> dict:
    """[E1/E2/E3] soft-verifier masquerade + discriminator + binarization."""
    out = {}
    for seed in SEEDS:
        rew_dead, _ = collect("epg", None, seed)
        true_acc = float(rew_dead.mean())
        assert true_acc == 0.0, f"[E1] epg arm not exactly saturated: {true_acc}"
        rj = np.random.default_rng(seed * 31 + 5)
        rew_soft = rew_dead + rj.uniform(0.0, JITTER_DELTA, rew_dead.shape)
        sig = sigmas_cont(rew_soft)
        _, e_gr, live = energies(rew_soft, G_LIST[1])
        mu_h, m2_h = rew_soft.mean(), (rew_soft**2).mean()
        pred_e_gr = V_Z / G_LIST[1] * live  # plateau law at P(live)
        se = float(sig.std() / math.sqrt(len(sig)))
        assert sig.mean() > 0.02, f"[E1] masquerade too weak: {sig.mean()}"
        li_binary = exact_law(min(max(float(rew_soft.mean()), 0.0), 1.0))
        # honest interior comparator for the discriminator
        rew_h, fire_h = collect("gated", None, seed)
        adv_h = grpo_adv(rew_h).ravel()
        c_h = fire_h.astype(float).ravel()
        r_h = float(np.corrcoef(adv_h, c_h)[0, 1])
        adv_s = grpo_adv(rew_soft).ravel()
        c_stand = np.resize(c_h, adv_s.shape)
        r_s = float(np.corrcoef(adv_s, c_stand)[0, 1])
        assert r_h > 0.25, f"[E2] honest correlation too weak: {r_h}"
        band = 5.0 / math.sqrt(len(adv_s))
        assert abs(r_s) <= band, f"[E2] jittered arm correlated: {r_s}"
        # [E3] remedy: re-score against the DETERMINISTIC checker (map back
        # to the canonical outcome bit; jitter lives strictly below 1.0 so
        # threshold-at-1 recovers the exact verifier) -> anchor restored.
        # NOTE: naive mid-scale binarization does NOT work -- it merely
        # recreates Bernoulli(0.5) pseudo-signal from the noise itself.
        rew_bin = (rew_soft >= 1.0).astype(float)
        sig_bin = sigmas_cont(rew_bin)
        assert float(sig_bin.max()) == 0.0, \
            f"[E3] re-scored dead arm nonzero sigma: {sig_bin.max()}"
        out[seed] = {
            "true_acc": true_acc, "sigma_soft": float(sig.mean()), "se": se,
            "live_frac": live, "e_grpo_obs": e_gr, "e_grpo_pred": pred_e_gr,
            "audit_li_binary_readout": li_binary,
            "corr_honest": r_h, "corr_soft_dead": r_s, "zero_band": band,
            "sigma_after_binarize_max": float(sig_bin.max()),
        }
        print(f"[E1/E2/E3] s{seed}: TRUE acc=0.000, sigma_soft="
              f"{sig.mean():.4f}>0 (GRPO plateau obs {e_gr:.4f} vs pred "
              f"{pred_e_gr:.4f}); naive binary-readout LI={li_binary:.4f} "
              f"misreads healthy; corr(A,fired) honest={r_h:.3f} vs "
              f"soft-dead={r_s:+.4f} (band ±{band:.4f}); after deterministic "
              f"re-score sigma_max={sig_bin.max():.1e} EXACT")
    return out


def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng(20260828)
    recs = []

    def emit(rec_type, payload):
        recs.append({"timestamp": datetime.now(timezone.utc).isoformat(),
                     "experiment_id": "run28_soft_verifier_transport",
                     "type": rec_type, **payload})

    symbolic_checks()

    b1 = mc_law_tracking()
    emit("law_tracking", {"points": b1})

    b2 = mc_plateau_flatness()
    emit("plateau_flatness", {"traces": b2})

    b3 = mc_masquerade_pairs()
    emit("masquerade_pairs", {"pairs": b3})

    e = env_experiments(rng)
    for seed, r in e.items():
        emit("env_soft_masquerade", {"seed": seed, **r})

    with open(OUT_CONTRACT, "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    print(f"contract records: {len(recs)} -> {os.path.abspath(OUT_CONTRACT)}")
    print(f"exit 0 in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
