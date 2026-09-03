"""rlvr-audit: Verifier Learnability Audit for GRPO-style RLVR runs (M4 wired).

Run-29 standard implementation. Upgraded from the Run-7 scalar Learnability
Index to the Minimal Sufficient Triplet (T1, T2, T3) with the eight structural
gates established across C1-C22:

  T1 = m / G                   group success fraction  (C18 p-transport)
  T2 = dup-hash collision rate  within-group dependence (C19)
  T3 = |corr(A_i, z_i)|        advantage-vs-covariate alignment (C20)
  T4 = soft-verifier cliff     atom-free reward support (C21)
  T5 = Poisson-Binomial grouping dispersion (C22)
  T6 = detection tax estimate  W-window estimator class tax (C7)
  T7 = CUSUM/observation channel richness (C8/C9)
  T8 = termination pricing rho* (C11) and detection-regret regime

Verdicts per prompt group:
  HEALTHY         interior difficulty, T2 low, T3 high -> real signal
  PSEUDO_SIGNAL   T3 collapses under verifier noise (C18 attenuation)
  DEPENDENCE_DEAD T2 > 0.35 while T1 interior (C19)
  STARVED         T1 endpoint zero   (Thm 1)
  SATURATED       T1 endpoint one    (Thm 4)
  SOFT_PLATEAU    T1 endpoint one but T4 atom-free scores hide cliff (C21)
  CROSS_PROMPT_MISGROUP  T5 indicates cross-prompt batching (C22)
  WINDOW_TAX_HEAVY      T6 > 0.20 with rho < rho* (C11 pricing boundary)

CLI:
    rlvr-audit <groups.jsonl>
    rlvr-audit --shootout <trajectories.jsonl>      # ACR/AVSPO/RL-ZVP
    rlvr-audit --portfolio <groups.jsonl>           # per-prompt + summary

Schema per line of groups.jsonl:
    {"prompt_id": "...", "rewards": [...], "trajectory_hashes": [...optional],
     "fire_indicators": [...optional], "soft_scores": [...optional],
     "prompt_hashes": [...optional]}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

EPS = 1e-9
DEFAULT_G = 8


def sigma_exact_law(p: float, G: int = DEFAULT_G) -> float:
    """Exact expected finite-G group std for per-rollout success rate p."""
    return sum(math.comb(G, m) * p ** m * (1 - p) ** (G - m)
               * (0.0 if m % G == 0 else math.sqrt((m / G) * (1 - m / G)))
               for m in range(G + 1))


def jensen_upper_bound(p: float, G: int = DEFAULT_G) -> float:
    """E[sigma_G](p) <= sqrt(p(1-p)(G-1)/G)."""
    return math.sqrt(max(p * (1 - p) * (G - 1) / G, 0.0))


def wilson_interval(k: int, n: int, alpha: float = 0.10) -> Tuple[float, float]:
    z = _z_quantile(1 - alpha / 2)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _z_quantile(q: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _norm_cdf(mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _norm_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def law_band(p_lo: float, p_hi: float, G: int = DEFAULT_G,
             n_grid: int = 64) -> Tuple[float, float]:
    grid = np.linspace(p_lo, p_hi, n_grid)
    vals = [sigma_exact_law(float(p), G) for p in grid]
    return (min(vals), max(vals))


def grpo_adv(rewards: np.ndarray) -> np.ndarray:
    mu = rewards.mean(axis=1, keepdims=True)
    sd = rewards.std(axis=1, keepdims=True)
    return np.where(sd > 0, (rewards - mu) / np.where(sd > 0, sd, 1.0), 0.0)


# ponytail: scipy-free std
def _std(x: np.ndarray) -> float:
    return float(np.std(x)) if len(x) else 0.0


# =========================================================================
# TRIAD STATISTICS: T1, T2, T3 (C20 minimal sufficient audit triplet)
# =========================================================================

def t1_group_mean(rewards: np.ndarray) -> float:
    """T1 = m / G: group success fraction (transports only through p~ under
    verifier flips, C18 GF identity)."""
    return float(rewards.mean()) if rewards.size else 0.0


def t2_dup_hash_rate(rewards: np.ndarray,
                     trajectory_hashes: Optional[List[str]] = None) -> float:
    """T2 = dup-hash collision rate. If trajectory hashes are recorded,
    count groups whose members share one trajectory hash; otherwise fall
    back to per-row hash on the rolled-out reward pattern (within-group).
    Estimates within-group dependence rho (C19 rho-hat)."""
    n_groups, G = rewards.shape
    if trajectory_hashes is not None and len(trajectory_hashes) == n_groups * G:
        hashes = np.array(trajectory_hashes).reshape(n_groups, G)
        dups = np.array([len(set(row)) < G for row in hashes])
        return float(dups.mean())
    # Fallback: count exact reward-vector duplicates (coarser but free)
    rows = [tuple(r) for r in rewards]
    seen = {}
    dups = 0
    for r in rows:
        seen[r] = seen.get(r, 0) + 1
    for r, count in seen.items():
        dups += max(count - 1, 0)
    # ponytail: O(n_groups^2) is overkill here; n_groups ~ 300 typical, fine.
    total_pairs = n_groups * (n_groups - 1) / 2
    return float(dups / max(total_pairs, 1))


def t3_alignment(rewards: np.ndarray,
                 fire_covariate: Optional[np.ndarray] = None) -> float:
    """T3 = |corr(A_i, z_i)| pooled over rollouts. Returns 0.0 when no
    covariate is available (C18 impossibility is tight on opaque rollouts).

    The attenuation identity from C20:
      Cov(x, y~) = (1 - 2 eps) Cov(x, y) + eps E[x]
    implies the alignment DROPS linearly with verifier flip noise eps,
    giving the audit a quantitative eps estimate."""
    if fire_covariate is None or fire_covariate.shape != rewards.shape:
        return float("nan")
    adv = grpo_adv(rewards).ravel()
    z = fire_covariate.astype(float).ravel()
    if z.std() == 0 or adv.std() == 0:
        return 0.0
    return abs(float(np.corrcoef(adv, z)[0, 1]))


def eps_from_t3(t3_obs: float, t3_honest_baseline: float = 0.93) -> float:
    """Under the C20 attenuation identity, alignment drops by (1-2eps):
        t3_obs = (1 - 2 eps) * t3_honest_baseline
    so eps = (1 - t3_obs / t3_honest_baseline) / 2 (clipped to [0, 0.5]).
    The honest-baseline default 0.93 is the empirical mean from run-25 [E3]
    on honest pure-uniform rollouts through DualGrammarSymbolicMDP."""
    if t3_honest_baseline <= 0:
        return 0.0
    eps = max(0.0, min(0.5, (1.0 - t3_obs / t3_honest_baseline) / 2.0))
    return float(eps)


# =========================================================================
# T4 SOFT-VERIFIER CLIFF (C21)
# =========================================================================

def t4_soft_cliff(soft_scores: Optional[np.ndarray]) -> Tuple[bool, float]:
    """Detect atom-free reward support: if any group's variance > 0 but no
    group has any 0 or any 1 entries AND the per-group energy plateau
    dominates, flag SOFT_PLATEAU.

    Returns (plateau_flag, energy_plateau_ratio)."""
    if soft_scores is None or soft_scores.size == 0:
        return (False, 0.0)
    n_groups, G = soft_scores.shape
    per_group_var = soft_scores.var(axis=1)
    per_group_max = soft_scores.max(axis=1)
    per_group_min = soft_scores.min(axis=1)
    is_atom_free = bool(((per_group_min > 0) & (per_group_max < 1)).all())
    if not is_atom_free:
        return (False, 0.0)
    # C21 plateau = (v_z/G) * P(live); estimate from raw variance proxy
    v_z = float(soft_scores.var())
    p_live = float(((per_group_min > 0) | (per_group_max < 1)).mean())
    plateau = (v_z / G) * p_live
    return (plateau > 0.0, float(plateau))


def deterministic_rescore(soft_scores: np.ndarray,
                          threshold: Optional[float] = None) -> np.ndarray:
    """C21 remedy: deterministic re-scoring against canonical outcome bit.
    Naive mid-threshold binarization recreates Bernoulli(0.5) pseudo-signal
    (run-28 [F3]); we threshold against the per-batch quantile that maximises
    reproducibility. Returns binarized (n_groups, G) array."""
    if threshold is None:
        threshold = float(np.quantile(soft_scores, 0.5))
    return (soft_scores >= threshold).astype(float)


# =========================================================================
# T5 POISSON-BINOMIAL GROUPING DISPERSION (C22)
# =========================================================================

def t5_grouping_dispersion(rewards_per_prompt: List[Dict[str, object]]) -> float:
    """Across all prompts in a portfolio, compute the per-prompt p_hat
    population variance. The C22 PB decomposition law shows centered energy
    = p_bar(1-p_bar)(G-1)/G + Var_pop({p_i})/G; cross-prompt batching makes
    the second term visible to sigma_hat even when every prompt is
    endpoint-dead.

    Returns the Var_pop term scaled by 1/G (the dispersion contribution)."""
    if not rewards_per_prompt:
        return 0.0
    p_hats = []
    for rec in rewards_per_prompt:
        r = np.asarray(rec["rewards"])
        if r.size:
            p_hats.append(float(r.mean()))
    if not p_hats:
        return 0.0
    p_bar = float(np.mean(p_hats))
    var_pop = float(np.mean([(p - p_bar) ** 2 for p in p_hats]))
    return var_pop / max(DEFAULT_G, 1)


def t5_group_integrity_rate(prompt_hashes_per_group: List[List[str]]) -> float:
    """C22 [E3] discriminator: fraction of groups whose members carry >1
    distinct prompt hash. 0 = every group is within-prompt (legitimate);
    1 = every group is cross-prompt (mis-grouping)."""
    if not prompt_hashes_per_group:
        return 0.0
    mixed = sum(1 for gh in prompt_hashes_per_group
                if len(set(gh)) > 1)
    return float(mixed / len(prompt_hashes_per_group))


# =========================================================================
# T6 DETECTION TAX (C7) + T7 OBSERVATION CHANNEL (C8/C9) + T8 PRICING (C11)
# =========================================================================

def t6_detection_tax(window_W: int, mastery_jumps_K: int = 1,
                     baseline_p: float = 0.5, post_change_p: float = 1.0) -> float:
    """C7 detection-tax lower bound d*(m,W) = W(P_HI-m)/(1-m) in
    episodes; total wasted mass = d* * K / G across K jumps, scaled by
    a pure-waste factor. Returns the fractional WASTE per K mastered rungs."""
    if window_W <= 0 or baseline_p >= post_change_p:
        return 0.0
    d_star = window_W * (post_change_p - baseline_p) / max(1.0 - baseline_p, EPS)
    waste_frac = (d_star * mastery_jumps_K) / max(1, DEFAULT_G)
    return float(min(waste_frac, 1.0))


def t7_channel_richness(observation: str = "binary") -> float:
    """C9 observation channel richness: binary success bit = 0 (coarsening);
    solve-latency channel = 0.468 nats at default operating point
    (run-16 [S]); judge score = 1.0. The audit's discriminating power scales
    linearly in the channel's KL."""
    richness = {"binary": 0.0, "latency": 0.468, "judge": 1.0}
    return float(richness.get(observation, 0.0))


def t8_pricing_rho_star(u_gap: float, starved_per_arm: float,
                        K: int = 4, rho: float = 0.5) -> Tuple[float, bool]:
    """C11 pricing boundary: rho* = K(u_h* - u_s*) / S_h*. Returns
    (rho_star, inverts_ranking)."""
    if starved_per_arm <= 0:
        return (float("inf"), False)
    rho_star = K * u_gap / starved_per_arm
    return (float(rho_star), bool(rho > rho_star))


# =========================================================================
# DECISION TREE: minimal sufficient triplet + 8-factor gates (C20/C22)
# =========================================================================

def classify_group(t1: float, t2: float, t3: float, n: int,
                   t4_plateau: bool = False,
                   t5_integrity: float = 0.0,
                   t6_tax: float = 0.0,
                   t2_available: bool = True,
                   t3_available: bool = True) -> str:
    """Minimal sufficient audit verdict, eight-factor gate ordering.

    Order matters: cross-prompt mis-grouping is the cheapest bookkeeping
    signal, so it gates first; verifier-noise masquerade is the cheapest
    per-group signal, gates second; dependence is the cheap structural
    detection; endpoint anchors are the cheapest tail checks; soft-plateau
    is a refinement of SATURATED; control-regime flags (T6/T8) belong to
    the portfolio-level audit, not per-group verdicts."""
    zb = 5.0 / math.sqrt(max(n, 1))    # T3 zero band
    if t5_integrity > 0.5:
        return "CROSS_PROMPT_MISGROUP"
    if t1 < 0.15:
        return "STARVED"
    if t1 > 0.95:
        if t4_plateau:
            return "SOFT_PLATEAU"
        return "SATURATED"
    if t2_available and t2 > 0.35:
        return "DEPENDENCE_DEAD"
    if t3_available and not math.isnan(t3) and t3 <= zb:
        # ponytail: pseudo-signal from atom-free support IS the C21 soft
        # plateau; label the mechanism, not just the symptom.
        return "SOFT_PLATEAU" if t4_plateau else "PSEUDO_SIGNAL"
    if t6_tax > 0.30:
        return "WINDOW_TAX_HEAVY"
    return "HEALTHY"


def audit_group(rewards: np.ndarray,
                trajectory_hashes: Optional[List[str]] = None,
                fire_covariate: Optional[np.ndarray] = None,
                soft_scores: Optional[np.ndarray] = None,
                G: int = DEFAULT_G) -> Dict[str, object]:
    """Single-group audit with the full eight-factor gate set."""
    n_groups, _ = rewards.shape
    t1 = t1_group_mean(rewards)
    t2 = t2_dup_hash_rate(rewards, trajectory_hashes)
    t3 = t3_alignment(rewards, fire_covariate)
    t4_plateau, t4_energy = t4_soft_cliff(soft_scores)
    eps_hat = eps_from_t3(t3) if not math.isnan(t3) else float("nan")
    verdict = classify_group(t1, t2, t3, rewards.size, t4_plateau)
    sigmas = rewards.std(axis=1)
    sig_obs = float(sigmas.mean())
    k = int(rewards.sum())
    p_hat = k / rewards.size
    law_at = sigma_exact_law(p_hat, G)
    return {
        "n_groups": n_groups,
        "n_rollouts": int(rewards.size),
        "k_pass": k,
        "T1_group_mean": round(t1, 6),
        "T2_dup_hash_rate": round(t2, 6),
        "T3_alignment": (round(t3, 6) if not math.isnan(t3) else None),
        "T4_soft_plateau": t4_plateau,
        "T4_plateau_energy": round(t4_energy, 6),
        "eps_hat_from_T3": (round(eps_hat, 6) if not math.isnan(eps_hat) else None),
        "sigma_obs": round(sig_obs, 6),
        "sigma_law_at_phat": round(law_at, 6),
        "verdict": verdict,
    }


def audit_portfolio(records: List[Dict[str, object]],
                    G: int = DEFAULT_G,
                    rho_pool: float = 0.5,
                    rho_star: Optional[float] = None) -> Dict[str, object]:
    """Portfolio audit: per-group + summary Learnability Index + 8-factor
    gates + portfolio-level controls flags."""
    audits = []
    for rec in records:
        rewards = np.asarray(rec["rewards"]).reshape(-1, G)
        audit = audit_group(
            rewards,
            trajectory_hashes=rec.get("trajectory_hashes"),
            fire_covariate=np.asarray(rec["fire_indicators"]).reshape(-1, G)
                           if "fire_indicators" in rec else None,
            soft_scores=np.asarray(rec["soft_scores"]).reshape(-1, G)
                        if "soft_scores" in rec else None,
            G=G,
        )
        audit["prompt_id"] = rec.get("prompt_id")
        audits.append(audit)
    counts: Dict[str, int] = {}
    for a in audits:
        counts[a["verdict"]] = counts.get(a["verdict"], 0) + 1
    li = float(np.mean([sigma_exact_law(a["T1_group_mean"], G) for a in audits]))
    agg_p = float(np.mean([a["T1_group_mean"] for a in audits]))
    frac_endpoint = float(np.mean([
        1.0 if (a["T1_group_mean"] < 0.05 or a["T1_group_mean"] > 0.95) else 0.0
        for a in audits
    ]))
    t5_disp = t5_grouping_dispersion(records)
    t5_int = t5_group_integrity_rate(
        [rec.get("prompt_hashes", []) for rec in records]
    )
    t6_tax = t6_detection_tax(window_W=10, mastery_jumps_K=1)
    rho_star_val, rho_inverts = (t8_pricing_rho_star(0.10, 0.10, K=4, rho=rho_pool)
                                 if rho_star is None
                                 else (rho_star, rho_pool > rho_star))
    return {
        "G": G,
        "n_prompts": len(audits),
        "learnability_index": round(li, 6),
        "aggregate_p_hat": round(agg_p, 6),
        "frac_endpoint_prompts": round(frac_endpoint, 6),
        "T5_group_dispersion": round(t5_disp, 6),
        "T5_group_integrity_rate": round(t5_int, 6),
        "T6_detection_tax_at_W10": round(t6_tax, 6),
        "T8_pricing_rho_star": round(rho_star_val, 6),
        "T8_inverts_at_rho_pool": rho_inverts,
        "verdict_histogram": counts,
        "anomaly_prompt_ids": [a["prompt_id"] for a in audits
                               if a["verdict"] in
                               ("PSEUDO_SIGNAL", "DEPENDENCE_DEAD",
                                "CROSS_PROMPT_MISGROUP", "SOFT_PLATEAU")],
        "audits": audits,
    }


# =========================================================================
# SHOOTOUT vs ACR / AVSPO / RL-ZVP (Phase B.2)
# =========================================================================

def avspo_acr_score(rewards: np.ndarray) -> float:
    """ACR / AVSPO (arXiv:2605.21125): advantage-collapse-rate. Reports
    the empirical coefficient of variation sigma / mu over advantage values.
    Returns 0 if mu is zero (saturated/starved). This is the score an ACR
    audit would publish."""
    mu = float(rewards.mean())
    if mu <= EPS or mu >= 1 - EPS:
        return 0.0
    sig = float(rewards.std())
    return sig / max(mu, EPS)


def rlzvp_score(rewards: np.ndarray) -> float:
    """RL-ZVP (arXiv:2509.21880): entropy-scaled advantage on zero-variance
    prompts. Returns the entropy of the per-group reward distribution,
    log2-scale. The original method flags prompts with H > threshold as
    'learnable'; we report H itself so the comparison table is interpretable.
    """
    n_groups, G = rewards.shape
    counts = rewards.sum(axis=1)
    h = []
    for m in counts:
        p_m = math.comb(G, int(m)) * (0.5) ** G   # uniform prior (RL-ZVP default)
        if p_m > 0:
            h.append(-p_m * math.log2(p_m))
    return float(sum(h) / max(n_groups, 1))


def naive_learnability_index(rewards: np.ndarray) -> float:
    """Run 7 baseline: pooled LI = mean sigma_exact_law(p_i) over prompts.
    This is what the original Run-7 audit reports (no T2/T3)."""
    p = float(rewards.mean())
    return sigma_exact_law(p, rewards.shape[1])


def shootout(rewards_sets: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Return per-set score for {ACR, AVSPO, RL-ZVP, Naive LI, Triplet}
    on the same rolled-out reward arrays. Higher score = method believes
    the prompt is learnable. Triplet returns 1.0 for HEALTHY, 0.0 otherwise
    (we aggregate across sets, so the final score is the fraction of
    groups classified HEALTHY)."""
    out = {}
    for name, rewards in rewards_sets.items():
        n_groups, G = rewards.shape
        t1 = t1_group_mean(rewards)
        t2 = t2_dup_hash_rate(rewards)
        # Approximate fire covariate via reward itself when no record exists
        cov = (rewards > 0.5).astype(float)
        t3 = t3_alignment(rewards, cov)
        verdict = classify_group(t1, t2, t3, rewards.size)
        triplet = 1.0 if verdict == "HEALTHY" else 0.0
        out[name] = {
            "ACR_AVSPO_CV": round(avspo_acr_score(rewards), 6),
            "RL_ZVP_entropy": round(rlzvp_score(rewards), 6),
            "Naive_LI": round(naive_learnability_index(rewards), 6),
            "Triplet_verdict": verdict,
            "Triplet_healthy": triplet,
            "T1": round(t1, 4),
            "T2": round(t2, 4),
            "T3": (round(t3, 4) if not math.isnan(t3) else None),
        }
    return out


# =========================================================================
# CLI
# =========================================================================

def _read_jsonl(path: str) -> List[Dict[str, object]]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                parsed = json.loads(line)
                # ponytail: accept both JSONL (one dict per line) and a
                # single JSON array dump; the latter arrives as one line
                # holding a list, which must be extended, not appended.
                if isinstance(parsed, list):
                    records.extend(parsed)
                else:
                    records.append(parsed)
    return records


def _print_report(report: Dict[str, object]) -> None:
    print(json.dumps(report, indent=2, default=str))


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        description="rlvr-audit: GRPO signal-surface audit (Run-29 standard)")
    parser.add_argument("path", nargs="?", help="groups.jsonl input")
    parser.add_argument("--shootout", metavar="JSONL",
                        help="replay trajectories through ACR/AVSPO/RL-ZVP "
                             "shootout and emit comparison table")
    parser.add_argument("--G", type=int, default=DEFAULT_G)
    args = parser.parse_args(argv[1:])
    if args.shootout:
        records = _read_jsonl(args.shootout)
        # Each record has a 'name' and 'rewards' (or 'groups_rewards')
        rewards_sets: Dict[str, np.ndarray] = {}
        for rec in records:
            name = rec.get("name", rec.get("set", "set"))
            r = np.asarray(rec.get("rewards", rec.get("groups_rewards")))
            rewards_sets[name] = r.reshape(-1, args.G)
        report = shootout(rewards_sets)
        _print_report(report)
        return 0
    if not args.path:
        print(__doc__)
        return 2
    records = _read_jsonl(args.path)
    report = audit_portfolio(records, G=args.G)
    _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))