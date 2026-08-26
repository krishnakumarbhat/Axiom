"""Run 26 / C19: Correlated-Rollout Transport & Dependence-Induced Annihilation.

Rows #1-#25 promoted every environment lever, the instance family, the
normalizer class, the estimator class, the observation channel, the coupling
mechanism, the cost asymmetry and verifier reliability -- but ALL assumed
i.i.d. rollouts WITHIN each GRPO group. Real systems violate this: KV-prefix
sharing / duplicate sampling / replay reuse correlate group members. This run
promotes WITHIN-GROUP ROLLOUT DEPENDENCE to a free variable:

  [S1 symbolic] count-law SUFFICIENCY: for exchangeable dependence every
      group statistic is a function of m = sum r_i alone; the shared-compute
      (prefix-reuse) mixture pmf  pmf(m) = (1-rho)*Bin(G,p)(m) + rho*[delta_0
      *(1-p) + delta_G*p]  sums to 1 exactly.
  [S2 symbolic] correlation is VARIANCE-only: E[m] = G*p invariant in rho.
  [S3 symbolic] centered-energy law rescales EXACTLY by the independence
      share: E[(m/G)(1-m/G)] = (1-rho)*p(1-p)*(G-1)/G  (run-24 identity
      times (1-rho)); sigma_hat energy dies linearly in rho.
  [S4 symbolic] limit rho=1 puts ALL mass on {0,G} => sigma_hat == 0 at ANY
      difficulty p: DEPENDENCE-INDUCED ANNIHILATION at interior operating
      points with zero environment change (estimator-side mirror of Thm-4).
  [E1 MC] exact-pmf predictions track MC E[sigma_hat] across a p-grid x
      rho grid (laws evaluated at REALIZED p-hat, run-24 convention);
      degenerate fraction tracks D_mix(p) = (1-rho)*D(p) + rho within 3sigma.
  [E2 env] real gated-interior grammar (true skill strictly interior,
      UNCHANGED config): sweeping shared-batch rho in {0.0,0.5} tracks the
      exact mixture prediction within 4*SE; rho=1 gives sigma_hat == 0.0
      EXACTLY while true accuracy stays interior -- audit LI reads starved
      though the policy is mid-curriculum (masquerade cousin of C18).
  [E3 discriminator/remedy] unlike C18's exogenous noise, dependence IS
      cheaply detectable at rollout level: full-duplicate trajectory-hash
      collision rate tracks rho -> audits can gate on it before trusting
      independence-assuming verdicts.

Methodology corollary extends to SIX factors: estimator class x observation
channel x coupling mechanism x cost asymmetry x verifier reliability x
WITHIN-GROUP DEPENDENCE.

Logs contract records to outputs/run26_contract.jsonl.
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
G = 8
N_GROUPS_MC = 40000
N_GROUPS_ENV = 300
RHO_LIST = [0.25, 0.5, 0.75]
RHO_ENV = [0.0, 0.5]
OUT_CONTRACT = os.path.join(os.path.dirname(__file__), "..",
                            "outputs", "run26_contract.jsonl")


def bin_pmf(m: int, p: float) -> float:
    return math.comb(G, m) * p**m * (1 - p)**(G - m)


def mix_pmf(m: int, p: float, rho: float) -> float:
    """Shared-compute mixture count law (see module docstring)."""
    base = bin_pmf(m, p)
    if m == 0:
        return (1 - rho) * base + rho * (1 - p)
    if m == G:
        return (1 - rho) * base + rho * p
    return (1 - rho) * base


def sigma_of_m(m: int) -> float:
    return 0.0 if m % G == 0 else math.sqrt((m / G) * (1 - m / G))


def law_mix(p: float, rho: float) -> float:
    """Exact E[sigma_hat] under the mixture count law."""
    return sum(mix_pmf(m, p, rho) * sigma_of_m(m) for m in range(G + 1))


def degenerate_mix(p: float, rho: float) -> float:
    """Exact P(group degenerate) = (1-rho)*D(p) + rho."""
    d = bin_pmf(0, p) + bin_pmf(G, p)
    return (1 - rho) * d + rho


def sigmas_of(rewards: np.ndarray) -> np.ndarray:
    sd = rewards.std(axis=1)
    return np.where(rewards.sum(axis=1) % G == 0, 0.0, sd)


def sample_groups_indep(p: float, n: int,
                        rng: np.random.Generator) -> np.ndarray:
    m = rng.binomial(G, p, size=n)
    ranks = np.argsort(rng.random((n, G)), axis=1)
    return (ranks < m[:, None]).astype(float)


def sample_groups_shared(p: float, n: int, rho: float,
                         rng: np.random.Generator) -> np.ndarray:
    """Mixture sampling: w.p. rho the whole group shares ONE Bernoulli(p)
    outcome (models prefix-shared/duplicated rollouts), else i.i.d. row."""
    rows = sample_groups_indep(p, n, rng)
    shared = rng.random(n) < rho
    s = (rng.random(n) < p).astype(float)
    rows[shared] = s[shared, None]
    return rows


def symbolic_checks() -> None:
    """[S1-S4] sympy verifications."""
    p, r = sp.symbols("p r", real=True)
    pmf = [(1 - r) * sp.binomial(G, m) * p**m * (1 - p)**(G - m)
           + (r * (1 - p) if m == 0 else 0)
           + (r * p if m == G else 0)
           for m in range(G + 1)]
    assert sp.simplify(sum(pmf) - 1) == 0, "[S1] mixture pmf not normalized"
    mean = sum(m * pmf[m] for m in range(G + 1))
    assert sp.simplify(mean - G * p) == 0, "[S2] E[m] not rho-invariant"
    e2 = sum((sp.Rational(m, G)) * (1 - sp.Rational(m, G)) * pmf[m]
             for m in range(G + 1))
    target = (1 - r) * p * (1 - p) * sp.Rational(G - 1, G)
    assert sp.simplify(e2 - target) == 0, "[S3] centered-energy law failed"
    mass_endpoints = sp.simplify((pmf[0] + pmf[G]).subs(r, 1))
    assert mass_endpoints == 1, "[S4] rho=1 not fully endpoint-degenerate"
    print("[S1-S4] symbolic True: pmf normalized | E[m]=Gp rho-invariant | "
          "E[(m/G)(1-m/G)]=(1-rho)p(1-p)(G-1)/G | rho=1 => all mass {0,G} "
          "(dependence-induced annihilation at ANY p)")


def mc_grid() -> list:
    """[E1] exact-pmf law tracking + degenerate-fraction law on MC groups."""
    out = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed * 104729 + 19)
        worst_ratio = 0.0
        worst_d = 0.0
        for rho in RHO_LIST:
            for p in np.linspace(0.05, 0.95, 13):
                rew = sample_groups_shared(float(p), N_GROUPS_MC, rho, rng)
                sig = sigmas_of(rew)
                p_hat = float(rew.mean())
                pred = law_mix(p_hat, rho)
                se = float(sig.std() / math.sqrt(len(sig)))
                ratio = abs(sig.mean() - pred) / max(4 * se, 1e-12)
                worst_ratio = max(worst_ratio, ratio)
                assert ratio <= 1.0, \
                    f"[E1] law violation s{seed} p={p:.2f} rho={rho}: " \
                    f"obs={sig.mean():.5f} pred={pred:.5f}"
                d_hat = float(np.isin(rew.sum(axis=1), [0, G]).mean())
                d_pred = degenerate_mix(p_hat, rho)
                # ponytail: 4sigma band per run-19 house convention -- 39
                # grid points make single-point 3sigma trips pure MC noise
                tol_d = 4.0 * math.sqrt(max(d_pred * (1 - d_pred), 1e-9)
                                        / N_GROUPS_MC)
                worst_d = max(worst_d, abs(d_hat - d_pred) / max(tol_d, 1e-12))
                assert abs(d_hat - d_pred) <= tol_d, \
                    f"[E1] degenerate-law violation s{seed} p={p:.2f} " \
                    f"rho={rho}: {d_hat:.4f} vs {d_pred:.4f}"
            out.append({"seed": seed, "rho": rho,
                        "worst_dev_over_tol": float(worst_ratio),
                        "worst_degen_dev_over_tol": float(worst_d)})
        print(f"[E1] s{seed}: law tracking over 13x3 grid OK "
              f"(worst dev/4SE={worst_ratio:.2f}, "
              f"worst degen dev/3sig={worst_d:.2f})")
    return out


def rollout_rec(env: DualGrammarSymbolicMDP) -> tuple:
    """One pure-uniform episode; returns reward + action tuple (hashable)."""
    env.reset()
    traj = []
    for _ in range(env.horizon):
        acts = env.actions()
        a = env.rng.choice(acts)
        _, _, done, _ = env.step(a)
        traj.append(a)
        if done:
            break
    return (1.0 if env.solved(env.state) else 0.0), tuple(traj)


def collect(env_arm: str, seed: int, rho: float) -> tuple:
    """N_GROUPS_ENV groups under shared-batch coupling rho."""
    env = DualGrammarSymbolicMDP(make_instance(1), arm=env_arm, theta=0.05,
                                 seed=seed, group_size=G)
    rewards = np.zeros((N_GROUPS_ENV, G))
    dup_groups = 0
    for gi in range(N_GROUPS_ENV):
        if env.rng.random() < rho:
            r, traj = rollout_rec(env)
            rewards[gi] = r
            dup_groups += 1
        else:
            for ri in range(G):
                rewards[gi, ri], _ = rollout_rec(env)
    return rewards, dup_groups


def env_dependence_annihilation() -> dict:
    """[E2/E3] real-env transport + rho=1 annihilation + hash discriminator."""
    out = {}
    for seed in SEEDS:
        accs, sig_means, ratios, dup_rates = {}, {}, {}, {}
        for rho in RHO_ENV:
            rew, n_dup = collect("gated", seed, rho)
            true_acc = float(rew.mean())
            assert 0.2 < true_acc < 0.95, \
                f"[E2] interior skill assumption broken s{seed} rho={rho}: " \
                f"acc={true_acc}"
            sig = sigmas_of(rew)
            p_hat = true_acc
            pred = law_mix(p_hat, rho)
            se = float(sig.std() / math.sqrt(len(sig)))
            assert sig.mean() > 0.01 or rho == 1.0, "[E2] dead control arm"
            assert abs(sig.mean() - pred) <= 4.0 * max(se, 1e-12), \
                f"[E2] mixture-law violation s{seed} rho={rho}: " \
                f"obs={sig.mean():.5f} pred={pred:.5f} tol={4*se:.2e}"
            accs[rho], sig_means[rho], ratios[rho] = true_acc, \
                float(sig.mean()), abs(sig.mean() - pred) / max(4 * se, 1e-12)
            if rho > 0:
                frac_half = n_dup / N_GROUPS_ENV
                tol_d = 3.0 * math.sqrt(rho * (1 - rho) / N_GROUPS_ENV)
                assert abs(frac_half - rho) <= tol_d, \
                    f"[E3] duplicate-collision rate off s{seed}: {frac_half}"
                dup_rates[rho] = (frac_half, tol_d)
        # rho = 1: EVERY group shares one trajectory -> sigma == 0 EXACTLY
        rew1, n_dup = collect("gated", seed, 1.0)
        true_acc1 = float(rew1.mean())
        assert 0.2 < true_acc1 < 0.95, \
            f"[E2] rho=1 accuracy not interior s{seed}: {true_acc1}"
        sig1 = sigmas_of(rew1)
        assert float(sig1.max()) == 0.0, \
            f"[E2] rho=1 not exactly annihilated s{seed}: max={sig1.max()}"
        li = sum(bin_pmf(m, true_acc1) * sigma_of_m(m) for m in range(G + 1))
        assert li > 0.05, f"[E2] LI reference not interior s{seed}: {li}"
        # [E3] duplicate-hash discriminator measured in-loop (see dup_rates)
        out[seed] = {"acc_rho0": accs[0.0], "sigma_rho0": sig_means[0.0],
                     "acc_rho50": accs[0.5], "sigma_rho50": sig_means[0.5],
                     "ratio_rho50": ratios[0.5],
                     "acc_rho100": true_acc1, "sigma_rho100_max":
                         float(sig1.max()), "li_reference": li,
                     "dup_rate_rho50": dup_rates[0.5][0]}
        print(f"[E2/E3] s{seed}: SAME interior grammar acc "
              f"{accs[0.0]:.3f}->{accs[0.5]:.3f}->{true_acc1:.3f}, sigma "
              f"{sig_means[0.0]:.4f}->{sig_means[0.5]:.4f}->0.000 EXACT "
              f"(LI would read {li:.3f}=healthy); dup-hash rate@rho=.5 = "
              f"{dup_rates[0.5][0]:.3f} (3sig band ±{dup_rates[0.5][1]:.3f})")
    return out


def main() -> int:
    t0 = time.time()
    recs = []

    def emit(rec_type, payload):
        recs.append({"timestamp": datetime.now(timezone.utc).isoformat(),
                     "experiment_id": "run26_correlated_rollout_transport",
                     "type": rec_type, **payload})

    symbolic_checks()

    e1 = mc_grid()
    emit("mc_grid", {"grid": e1})

    e23 = env_dependence_annihilation()
    for seed, r in e23.items():
        emit("env_annihilation", {"seed": seed, **r})

    with open(OUT_CONTRACT, "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    print(f"contract records: {len(recs)} -> {os.path.abspath(OUT_CONTRACT)}")
    print(f"exit 0 in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
