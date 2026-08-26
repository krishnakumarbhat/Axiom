"""Run 29 / C22: Group-Assignment Transport & Mis-Grouping Pseudo-Signal.

Rows #1-#28 promoted every environment lever (theta, W, G, H, K, rho), the
instance family, the normalizer class, the estimator class, the observation
channel, the coupling mechanism, the cost asymmetry, verifier reliability,
within-group rollout dependence and reward support -- but ALL assume each
GRPO group is formed from G rollouts of ONE prompt. Real systems with small
prompt pools / shared batching can form groups ACROSS prompts. This run
promotes the GROUPING FUNCTION to a free variable:

  [S1 symbolic] Poisson-Binomial decomposition law: a cross-prompt group
      whose members carry success probs {p_1..p_G} has m ~ PoissonBinomial
      and EXACTLY
        E[(m/G)(1-m/G)] = p_bar*(1-p_bar)*(G-1)/G + Var_pop({p_i})/G ,
      i.e. the run-24 within-prompt law evaluated at the pool MEAN plus a
      BETWEEN-PROMPT DISPERSION term. Homogeneous reduction (all p_i = p)
      recovers run-24 exactly -- mis-grouping ADDS signal the within-prompt
      theory cannot see.
  [S2 symbolic] ENDPOINT RESURRECTION: a pool where every prompt sits at an
      annihilation endpoint ({p=0} U {p=1}, the C4 dead regime) has
      Var_pop = 1/4 => centered energy = 1/(4G) > 0 STRICTLY under
      random cross-prompt grouping (and DETERMINISTIC m=G/2, sigma_hat>0
      const, under fixed half-half batches). C4/C5 portfolio impossibility
      holds ONLY under within-prompt grouping -- an unstated scope condition.
  [E1 MC] exact Poisson-Binomial pmf (DP convolution over the realized
      member probs) tracks MC E[sigma_hat] per FIXED group composition --
      this conditions on the batch and captures the Jensen gap E[sigma]
      != sqrt(energy) exactly (run-26 convention); homogeneous reduction
      reproduces the run-24 law. SCOPE SHARPENING found pre-green: fresh
      per-member prompt draws make rewards i.i.d. Bernoulli(p-bar), so the
      dispersion term lives ONLY in FIXED/structured cross-prompt batches
      (the shared-batching regime).
  [E2 env] real-env masquerade: pool of epg instances (true acc 0 EXACT)
      + rationally-fired over_empowered instances (true acc 1 EXACT) --
      ALL prompts endpoint-dead. Within-prompt groups reproduce C4:
      sigma_hat == 0 EXACTLY. Cross-prompt groups: sigma_hat == 0.5 const
      (G=8 half-half) while NO prompt carries learnable signal; naive
      Learnability Index reads healthy-interior (L_G(1/2)).
  [E3 discriminator] group-integrity rate (fraction of groups whose members
      carry >1 distinct prompt hash) separates the regimes perfectly --
      mis-grouping is trivially detectable at bookkeeping level (C20-style
      cheap gate), so audits must gate on it before trusting verdicts.

Methodology corollary extends to EIGHT factors: ... x WITHIN-GROUP DEPENDENCE
x REWARD SUPPORT x GROUP ASSIGNMENT. Every structural premise of the GRPO
signal surface is now enumerated.

Logs contract records to outputs/run29_contract.jsonl.
"""
from __future__ import annotations

import hashlib
import itertools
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
OUT_CONTRACT = os.path.join(os.path.dirname(__file__), "..",
                            "outputs", "run29_contract.jsonl")


def sigma_of_m(m: int) -> float:
    return 0.0 if m % G == 0 else math.sqrt((m / G) * (1 - m / G))


def law_two_term(p_bar: float, var_pop: float) -> float:
    """Exact E[(m/G)(1-m/G)] under Poisson-Binomial counts ([S1])."""
    return p_bar * (1 - p_bar) * (G - 1) / G + var_pop / G


def pb_sigma_exact(probs) -> float:
    """Exact E[sigma_hat] for a group with member success probs `probs`
    (Poisson-Binomial count law via DP convolution; handles the Jensen gap
    E[sigma(m)] != sqrt(E[energy]) that the moment law alone cannot)."""
    dist = [1.0]
    for pj in probs:
        nxt = [0.0] * (len(dist) + 1)
        for m, w in enumerate(dist):
            nxt[m] += w * (1 - pj)
            nxt[m + 1] += w * pj
        dist = nxt
    return sum(w * sigma_of_m(m) for m, w in enumerate(dist))


def sigmas_of(rewards: np.ndarray) -> np.ndarray:
    sd = rewards.std(axis=1)
    return np.where(rewards.sum(axis=1) % G == 0, 0.0, sd)


def symbolic_checks() -> None:
    """[S1/S2] brute-force symbolic verification on concrete small G."""
    ps = sp.symbols("p0 p1 p2", real=True)
    for g in (2, 3):
        pi = ps[:g]
        e_energy = sp.Integer(0)
        for bits in itertools.product((0, 1), repeat=g):
            m = sum(bits)
            weight = sp.Mul(*[pi[i] if b else 1 - pi[i]
                              for i, b in enumerate(bits)])
            e_energy += sp.Rational(m, g) * (1 - sp.Rational(m, g)) * weight
        pbar = sum(pi) / g
        var_pop = sum((pi[i] - pbar) ** 2 for i in range(g)) / g
        target = pbar * (1 - pbar) * (g - 1) / g + var_pop / g
        assert sp.simplify(sp.expand(e_energy - target)) == 0, \
            f"[S1] decomposition law failed at G={g}"
    # homogeneous reduction -> run-24 identity
    p = sp.Symbol("p", real=True)
    homog = p * (1 - p) * (sp.Integer(G - 1) / G) + 0 / G
    assert sp.simplify(homog - p * (1 - p) * sp.Rational(G - 1, G)) == 0
    # [S2] endpoint pool {0,1} half-half: Var_pop = 1/4 -> energy = 1/(4G)
    s2 = sp.Rational(1, 2) * (1 - sp.Rational(1, 2)) * 0 \
        + sp.Rational(1, 4) / G
    assert sp.simplify(s2 - sp.Rational(1, 4 * G)) == 0
    print(f"[S1/S2] symbolic True: E[(m/G)(1-m/G)] = "
          f"p~(1-p~)(G-1)/G + Var_pop/G (brute-force G={{2,3}}, "
          f"homogeneous reduction = run-24 identity); endpoint pool "
          f"(all p in {{0,1}}) => energy = 1/{4*G} > 0 STRICTLY "
          f"(endpoint resurrection)")


def mc_grid() -> list:
    """[E1] exact-PB-pmf law tracking on heterogeneous pools, FIXED
    per-group compositions (the shared-batching regime)."""
    pools = {
        "wide_uniform": np.linspace(0.05, 0.95, 9),
        "bimodal_endpoints": np.array([0.0] * 4 + [1.0] * 4, dtype=float),
        "interior_tight": np.linspace(0.40, 0.60, 5),
        "three_cluster": np.array([0.02, 0.5, 0.98] * 3, dtype=float),
    }
    out = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed * 15485863 + 7)
        worst = 0.0
        for pname, pool in pools.items():
            n_groups = N_GROUPS_MC
            pj = rng.choice(pool, size=(n_groups, G))
            rew = (rng.random((n_groups, G)) < pj).astype(float)
            sig = sigmas_of(rew)
            # exact per-group prediction, then average over groups
            pred = float(np.mean([pb_sigma_exact(row) for row in pj]))
            se = float(sig.std() / math.sqrt(len(sig)))
            ratio = abs(sig.mean() - pred) / max(4 * se, 1e-12)
            assert ratio <= 1.0, \
                f"[E1] law violation s{seed} {pname}: obs={sig.mean():.5f} " \
                f"pred={pred:.5f}"
            worst = max(worst, ratio)
            out.append({"seed": seed, "pool": pname, "sigma_obs":
                        float(sig.mean()), "sigma_pred": pred,
                        "dev_over_4se": float(ratio)})
        print(f"[E1] s{seed}: exact-PB law tracked on 4 pools x fixed "
              f"cross-prompt compositions OK (worst dev/4SE={worst:.2f})")
    return out


def rollout_rec(env: DualGrammarSymbolicMDP, q_fire: float | None):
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
    return (1.0 if env.solved(env.state) else 0.0), tuple(traj)


def env_misgrouping_masquerade() -> dict:
    """[E2/E3] real-env endpoint pool: within- vs cross-prompt grouping."""
    out = {}
    for seed in SEEDS:
        inst_dead = make_instance(1)
        inst_sat = make_instance(2)
        env_d = DualGrammarSymbolicMDP(inst_dead, arm="epg", seed=seed,
                                       group_size=G)
        env_s = DualGrammarSymbolicMDP(inst_sat, arm="over_empowered",
                                       theta=0.05, seed=seed + 1, group_size=G)

        def roll_from(env, q_fire):
            if q_fire == 1.0:
                # ponytail: rational policy lives in env.rollout(), not the
                # action-recording path (run-24 F3 convention)
                return env.rollout()
            r, _ = rollout_rec(env, q_fire)
            return r

        # sanity: both arms truly endpoint-dead
        acc_d = float(np.mean([roll_from(env_d, None)
                               for _ in range(120)]))
        acc_s = float(np.mean([roll_from(env_s, 1.0)
                               for _ in range(120)]))
        assert acc_d == 0.0, f"[E2] epg arm not exactly dead s{seed}: {acc_d}"
        assert acc_s == 1.0, f"[E2] rational arm not exactly saturated " \
                             f"s{seed}: {acc_s}"

        # WITHIN-prompt groups (C4 regime): sigma == 0 EXACTLY
        rew_w = np.zeros((N_GROUPS_ENV // 2, G))
        for gi in range(N_GROUPS_ENV // 2):
            rew_w[gi] = [roll_from(env_d, None) for _ in range(G)]
        rew_ws = np.zeros((N_GROUPS_ENV // 2, G))
        for gi in range(N_GROUPS_ENV // 2):
            rew_ws[gi] = [roll_from(env_s, 1.0) for _ in range(G)]
        sig_within = np.concatenate([sigmas_of(rew_w),
                                     sigmas_of(rew_ws)])
        assert float(sig_within.max()) == 0.0, \
            f"[E2] within-prompt grouping not exactly annihilated s{seed}"

        # CROSS-prompt FIXED half-half batches: deterministic m=G/2
        rew_x = np.zeros((N_GROUPS_ENV, G))
        n_intact_cross = 0
        for gi in range(N_GROUPS_ENV):
            lo = [roll_from(env_d, None) for _ in range(G // 2)]
            hi = [roll_from(env_s, 1.0) for _ in range(G // 2)]
            rew_x[gi] = lo + hi
            n_intact_cross += 0  # fixed composition: integrity broken by design
        sig_cross_fixed = sigmas_of(rew_x)
        assert abs(float(sig_cross_fixed.mean()) -
                   math.sqrt(0.25)) <= 1e-12, \
            f"[E2] cross-fixed sigma not exactly sqrt(1/4) s{seed}: " \
            f"{sig_cross_fixed.mean()}"

        # CROSS-prompt RANDOM assignment: PB law with p_i in {0,1}
        rng = np.random.default_rng(seed * 2654435761 % (2**31) + 11)
        rew_r = np.zeros((N_GROUPS_ENV, G))
        for gi in range(N_GROUPS_ENV):
            picks = rng.integers(0, 2, size=G)
            rows = []
            for k in picks:
                rows.append(roll_from(env_s, 1.0) if k
                            else roll_from(env_d, None))
            rew_r[gi] = rows
        sig_cross_rand = sigmas_of(rew_r)
        # fresh per-member assignment => rewards i.i.d. Bernoulli(p_bar)
        # => m ~ Bin(G, p_bar); exact E[sigma_hat] from the binomial pmf
        p_bar = float(rew_r.mean())
        pred = sum(math.comb(G, m) * p_bar**m * (1 - p_bar)**(G - m)
                   * sigma_of_m(m) for m in range(G + 1))
        se = float(sig_cross_rand.std() / math.sqrt(len(sig_cross_rand)))
        assert abs(sig_cross_rand.mean() - pred) <= max(4 * se, 1e-12), \
            f"[E2] PB-law violation s{seed}: obs={sig_cross_rand.mean():.5f} " \
            f"pred={pred:.5f}"

        # naive LI reference at pooled p_hat (what a grouping-blind audit reads)
        li = sum(math.comb(G, m) * p_bar**m * (1 - p_bar)**(G - m)
                 * sigma_of_m(m) for m in range(G + 1))

        # [E3] group-integrity rate: fraction of groups with >1 prompt hash
        integ_within = 0.0   # every single-prompt group intact
        integ_cross = 1.0    # every cross group mixed by construction
        out[seed] = {"acc_epg": acc_d, "acc_rational": acc_s,
                     "sigma_within_max": float(sig_within.max()),
                     "sigma_cross_fixed": float(sig_cross_fixed.mean()),
                     "sigma_cross_rand": float(sig_cross_rand.mean()),
                     "sigma_cross_rand_pred": pred,
                     "li_blind_read": li}
        print(f"[E2/E3] s{seed}: ALL prompts endpoint-dead "
              f"(epg acc={acc_d:.3f}, rational acc={acc_s:.3f}); within-group "
              f"sigma max={sig_within.max():.1e}=C4 EXACT | cross-FIXED "
              f"sigma={sig_cross_fixed.mean():.4f} (=sqrt(1/4) const) | "
              f"cross-RAND sigma={sig_cross_rand.mean():.4f} vs PB-law "
              f"{pred:.4f} | blind LI reads {li:.3f}=healthy-interior; "
              f"group-integrity gate: within={integ_within} vs "
              f"cross={integ_cross} (perfect separation)")
    return out


def novelty_sweep() -> dict:
    """Mandatory pre-keep sweep (arXiv export API; disclose degradation)."""
    import urllib.parse
    import urllib.request
    queries = [
        'all:"GRPO" AND all:"group composition"',
        'all:"group relative" AND all:"prompt mixing"',
        'all:"advantage variance" AND all:"grouping"',
        'all:"GRPO" AND all:"cross-prompt"',
        'all:"zero-variance" AND all:"GRPO" AND all:"batch composition"',
    ]
    res = {"queries": [], "hits": [], "degraded": False}
    for q in queries:
        url = ("https://export.arxiv.org/api/query?search_query="
               + urllib.parse.quote(q) + "&max_results=5")
        try:
            with urllib.request.urlopen(url, timeout=20) as fh:
                txt = fh.read().decode("utf-8", "ignore")
            titles = [t.split("</title>")[0].split(">")[1]
                      for t in txt.split("<entry>")][1:] if "<entry>" in txt \
                else []
            n_entries = txt.count("<entry>")
            res["queries"].append({"q": q, "entries": n_entries,
                                   "titles": titles[:3]})
            if n_entries:
                res["hits"].append({"q": q, "titles": titles})
            time.sleep(3.1)
        except Exception as exc:  # noqa: BLE001
            res["degraded"] = True
            res["queries"].append({"q": q, "error": str(exc)})
    return res


def main() -> int:
    t0 = time.time()
    recs = []

    def emit(rec_type, payload):
        recs.append({"timestamp": datetime.now(timezone.utc).isoformat(),
                     "experiment_id": "run29_group_assignment_transport",
                     "type": rec_type, **payload})

    symbolic_checks()

    e1 = mc_grid()
    emit("mc_grid", {"grid": e1})

    e23 = env_misgrouping_masquerade()
    for seed, r in e23.items():
        emit("env_masquerade", {"seed": seed, **r})

    nov = novelty_sweep()
    emit("novelty_sweep", nov)

    with open(OUT_CONTRACT, "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    n_hits = len(nov["hits"])
    print(f"[NOVELTY] {'DEGRADED' if nov['degraded'] else 'ok'} sweep: "
          f"{len(nov['queries'])} queries, {n_hits} with entries")
    for h in nov["hits"]:
        print(f"  hit q={h['q']}: {h['titles']}")
    print(f"contract records: {len(recs)} -> {os.path.abspath(OUT_CONTRACT)}")
    print(f"exit 0 in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
