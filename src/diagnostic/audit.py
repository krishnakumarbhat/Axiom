"""rlvr-audit: Verifier Learnability Audit for GRPO-style RLVR runs (M4).

Given per-prompt binary reward groups from a rollout log, diagnoses WHY a
prompt carries no training signal, using the exact finite-G law
    E[sigma_G](p) = sum_m C(G,m) p^m (1-p)^(G-m) sqrt((m/G)(1-m/G))
rather than the population approximation sqrt(p(1-p)), which the Jensen
bound E[sigma_G](p) <= sqrt(p(1-p)(G-1)/G) shows OVERSTATES available
signal (run-4 finding: practical collapse region is wider than sqrt(p(1-p))
suggests).

Verdicts per prompt:
  starved    : all rollouts fail (p = 0 endpoint) -- verifier classes
               unreachable => Advantage Annihilation (Thm 1).
  saturated  : all rollouts succeed (p = 1 endpoint) -- re-collapse (Thm 4).
  healthy    : interior p-hat and observed group std consistent with the
               exact law inside its Wilson band.
  mismatch   : interior p-hat but std deviates from the law band -- non-
               Bernoulli reward structure or correlated rollouts.

Portfolio-level flags:
  masquerade                : aggregate p_hat looks interior (naive dashboards
                              read "learnable") while ~all prompts are
                              individually endpoint-dead (starved/saturated).
  structural_annihilation   : some prompt has interior pooled p_hat (Wilson CI
                              excludes both endpoints) yet EVERY one of its
                              groups is internally identical -- under i.i.d.
                              Bernoulli rewards this requires all-pass and
                              all-fail groups to coexist, whose probability is
                              O(p^G(1-p)^G) <= ~2^(1-G); the Thm-1 signature
                              of a verifier invariant along each prompt's
                              reachable set while varying across prompts.
"""
from __future__ import annotations

import json
import math
import sys
from typing import Dict, List, Optional

import numpy as np

EPS = 1e-9


def sigma_exact_law(p: float, G: int = 8) -> float:
    """Exact expected finite-G group std for per-rollout success rate p."""
    total = 0.0
    for m in range(G + 1):
        total += math.comb(G, m) * p ** m * (1 - p) ** (G - m) \
            * math.sqrt((m / G) * (1 - m / G))
    return total


def jensen_upper_bound(p: float, G: int = 8) -> float:
    """Closed-form Jensen cap: E[sigma_G](p) <= sqrt(p(1-p)(G-1)/G)."""
    return math.sqrt(max(p * (1 - p) * (G - 1) / G, 0.0))


def wilson_interval(k: int, n: int, alpha: float = 0.10) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (no normal-approx
    degeneracy at k=0 or k=n, unlike the Wald interval)."""
    z = _z_quantile(1 - alpha / 2)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _z_quantile(q: float) -> float:
    """Inverse standard-normal CDF via math.lgamma-free bisection (stdlib only)."""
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


def law_band(p_lo: float, p_hi: float, G: int = 8,
             n_grid: int = 64) -> tuple[float, float]:
    """Image of the exact law over the p-confidence interval."""
    grid = np.linspace(p_lo, p_hi, n_grid)
    vals = [sigma_exact_law(float(p), G) for p in grid]
    return (min(vals), max(vals))


def audit_prompt(rewards: List[float], G: int = 8, alpha: float = 0.10,
                 endpoint_tol: float = 0.02) -> Dict[str, object]:
    """Diagnose one prompt's training-signal status from its reward groups.

    Inputs : rewards -- flat list of binary rollout rewards for this prompt
             (n_groups * G rollouts, grouped consecutively).
    Outputs: record with p_hat, wilson CI, observed/law sigma, verdict.
    """
    assert len(rewards) % G == 0, f"rollouts ({len(rewards)}) not multiple of G={G}"
    n_groups = len(rewards) // G
    stds = [float(np.std(rewards[i * G:(i + 1) * G])) for i in range(n_groups)]
    sigma_obs = float(np.mean(stds))
    k = int(sum(rewards))
    p_hat = k / len(rewards)
    p_lo, p_hi = wilson_interval(k, len(rewards), alpha)
    law_lo, law_hi = law_band(p_lo, p_hi, G)

    if k == 0:
        verdict = "starved"
    elif k == len(rewards):
        verdict = "saturated"
    elif law_lo - EPS <= sigma_obs <= law_hi + EPS:
        verdict = "healthy"
    else:
        verdict = "mismatch"

    return {
        "n_rollouts": len(rewards), "n_groups": n_groups, "k_pass": k,
        "p_hat": round(p_hat, 6),
        "p_ci": [round(p_lo, 6), round(p_hi, 6)],
        "sigma_obs": round(sigma_obs, 6),
        "sigma_law_at_phat": round(sigma_exact_law(p_hat, G), 6),
        "law_band": [round(law_lo, 6), round(law_hi, 6)],
        "near_endpoint": bool(p_hi <= endpoint_tol or p_lo >= 1 - endpoint_tol),
        "all_groups_identical": bool(max(stds) == 0.0),
        "verdict": verdict,
    }


def audit_portfolio(prompt_records: List[Dict[str, List[float]]], G: int = 8,
                    alpha: float = 0.10, z_flag: float = 3.0
                    ) -> Dict[str, object]:
    """Audit a full prompt set: Learnability Index + pathology flags.

    Inputs : prompt_records -- list of {"prompt_id": str, "rewards": [...]}.
    Outputs: per-prompt audits + portfolio summary (LI, verdict histogram,
             masquerade + structural-annihilation flags).
    """
    audits = []
    for rec in prompt_records:
        a = audit_prompt(rec["rewards"], G=G, alpha=alpha)
        a["prompt_id"] = rec.get("prompt_id")
        audits.append(a)

    lis = [sigma_exact_law(a["p_hat"], G) for a in audits]
    li = float(np.mean(lis))

    counts: Dict[str, int] = {}
    for a in audits:
        counts[a["verdict"]] = counts.get(a["verdict"], 0) + 1

    # masquerade: aggregate accuracy looks learnable but every prompt is
    # individually endpoint-dead (no within-prompt signal anywhere).
    frac_endpoint = sum(1 for a in audits if a["near_endpoint"]) / max(len(audits), 1)
    agg_p = float(np.mean([a["p_hat"] for a in audits]))
    masquerade = bool(0.25 <= agg_p <= 0.75 and frac_endpoint >= 0.99)

    # structural annihilation: interior pooled p_hat with zero within-group
    # variance everywhere -- i.i.d.-impossible up to O(p^G(1-p)^G) per group.
    anomaly = [a for a in audits
               if a["all_groups_identical"] and not a["near_endpoint"]]
    # ponytail: count>=1 fires the flag; the exact tail bound (n_g * q_max^G)
    # is small enough at G>=4 that no z-test machinery is warranted yet.
    structural_annihilation = len(anomaly) > 0

    return {
        "G": G, "alpha": alpha, "n_prompts": len(audits),
        "learnability_index": round(li, 6),
        "aggregate_p_hat": round(agg_p, 6),
        "frac_endpoint_prompts": round(frac_endpoint, 6),
        "verdicts": counts,
        "anomaly_prompt_ids": [a["prompt_id"] for a in anomaly],
        "structural_annihilation_flag": bool(structural_annihilation),
        "masquerade_flag": masquerade,
        "prompts": audits,
    }


def main(argv: List[str]) -> int:
    """CLI: rlvr-audit <groups.jsonl>  where each line is
    {"prompt_id": "...", "rewards": [0.0, 1.0, ...]} (length = n_groups * G).
    """
    if len(argv) != 2:
        print(__doc__)
        return 2
    records = []
    with open(argv[1]) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    report = audit_portfolio(records)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
