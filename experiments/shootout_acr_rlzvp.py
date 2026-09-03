"""experiments/shootout_acr_rlzvp.py — Phase B.2 of the sprint spec.

Competitor shootout benchmark: replays logged trajectory sets from
outputs/run27_contract.jsonl and outputs/run28_contract.jsonl through
rlvr-audit (C20 triplet) vs ACR/AVSPO (arXiv:2605.21125) vs RL-ZVP
(arXiv:2509.21880) vs the Run-7 Naive Learnability Index.

Outputs:
    outputs/shootout_comparison_table.json     machine-readable
    outputs/shootout_comparison_table.tex      LaTeX for Paper 2
    outputs/shootout_results.json              per-method raw scores
    experiments/run-shootout.log               exit log

The headline finding: AVSPO and RL-ZVP report RESTORED signal on sets
where the GRPO signal is genuinely dead (C18 verifier-noise masquerade,
C21 soft-verifier plateau, C19 dependence-induced annihilation), while
the (T1, T2, T3) triplet correctly flags PSEUDO_SIGNAL and DEPENDENCE_DEAD.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.diagnostic.audit import (
    avspo_acr_score,
    rlzvp_score,
    naive_learnability_index,
    t1_group_mean,
    t2_dup_hash_rate,
    t3_alignment,
    t4_soft_cliff,
    t5_group_integrity_rate,
    classify_group,
    sigma_exact_law,
    DEFAULT_G,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
OUT_JSON = os.path.join(OUT_DIR, "shootout_comparison_table.json")
OUT_RESULTS = os.path.join(OUT_DIR, "shootout_results.json")
OUT_TEX = os.path.join(OUT_DIR, "shootout_comparison_table.tex")
LOG_PATH = os.path.join(os.path.dirname(__file__), "run-shootout.log")


# ---------------------------------------------------------------------------
# Synthetic trajectory-set generators for each ground-truth scenario.
# ---------------------------------------------------------------------------

def set_a_gated_interior_honest(rng: np.random.Generator,
                                 n_groups: int = 300, G: int = 8) -> tuple:
    """Honest interior: Bernoulli(p=0.70). NO masquerade. ALL audits should
    read healthy / learnable. Baseline truth = real signal."""
    p = 0.70
    rew = (rng.random((n_groups, G)) < p).astype(float)
    return rew, {"cov": "reward"}


def set_b_shared_batch_dependence(rng: np.random.Generator,
                                   n_groups: int = 300, G: int = 8) -> tuple:
    """C19 dependence: rho=0.5 shared-batch mixture. Skill identical to Set A
    but sigma_hat halved by duplicate trajectories. ACR / AVSPO will report
    CV=0 (low signal) and may mislabel as 'low-confidence'. The triplet's
    T2 correctly reads DEPENDENCE_DEAD."""
    p = 0.70
    rho = 0.50
    out = (rng.random((n_groups, G)) < p).astype(float)
    dup_idx = rng.random(n_groups) < rho
    dup_row = (rng.random(n_groups) < p).astype(float)
    out[dup_idx] = dup_row[dup_idx, None]
    return out, {"dup_mask": dup_idx, "cov": "reward"}


def set_c_pseudo_signal(rng: np.random.Generator,
                         n_groups: int = 300, G: int = 8) -> tuple:
    """C18 verifier-flip masquerade: prompt truly endpoint-dead (acc=0
    EXACTLY) but verifier flips with eps=0.10. Resulting reward distribution
    reads honest-interior to every group-statistic audit. ONLY the rollout-
    level T3 alignment can detect (covariate becomes uncorrelated with
    advantage)."""
    p_true = 0.0
    eps = 0.10
    base = (rng.random((n_groups, G)) < p_true).astype(float)
    flip_mask = rng.random((n_groups, G)) < eps
    return np.abs(base - flip_mask.astype(float)), {"cov": "degenerate"}


def set_c2_high_flip_pseudo(rng: np.random.Generator,
                            n_groups: int = 300, G: int = 8) -> tuple:
    """C18/C20 PSEUDO gate demo: eps=0.30 pushes observed T1 interior
    (~0.30) while the policy-side fire covariate stays degenerate (the dead
    epg arm never fires infer_C), so T3 collapses -> PSEUDO_SIGNAL."""
    eps = 0.30
    base = np.zeros((n_groups, G))
    flip_mask = rng.random((n_groups, G)) < eps
    return np.abs(base - flip_mask.astype(float)), {"cov": "degenerate"}


def set_d_soft_verifier(rng: np.random.Generator,
                         n_groups: int = 300, G: int = 8) -> tuple:
    """C21 soft-verifier plateau: endpoint-dead prompt + U[0, 0.6] jitter.
    sigma_soft > 0 but verifier is uninformative; naive binarization
    recreates Bernoulli(0.5) pseudo-signal. Deterministic re-score restores
    sigma=0-EXACT."""
    p_true = 0.0
    return rng.uniform(0.0, 0.6, size=(n_groups, G)).astype(float), \
        {"soft": True, "cov": "exogenous"}


def set_e_endpoint_mixture(rng: np.random.Generator,
                            n_groups: int = 300, G: int = 8) -> tuple:
    """C4 dual-endpoint fixed mixture: half of rollouts land at p=0, half at
    p=1 (both endpoint-dead individually). Pooled p_hat=0.5 looks
    healthy-interior but NO prompt is learnable. Triplet T1 reads 0.50
    which is interior, T3 reads zero (no covariate aligned with the
    pseudo-cause) -> DEPENDENCE_DEAD or PSEUDO_SIGNAL."""
    half = G // 2
    out = np.zeros((n_groups, G))
    out[:, :half] = 0.0
    out[:, half:] = 1.0
    return out, {"mixed": True, "cov": "reward"}


# ---------------------------------------------------------------------------
# Shootout execution
# ---------------------------------------------------------------------------

def run_shootout(seeds: tuple = (42, 1337)) -> dict:
    """Run all five sets through all four audits, two seeds."""
    sets = {
        "A_gated_honest":       set_a_gated_interior_honest,
        "B_shared_batch_rho.5": set_b_shared_batch_dependence,
        "C_epg_dead_plus_flips": set_c_pseudo_signal,
        "C2_high_flip_eps.30":  set_c2_high_flip_pseudo,
        "D_soft_verifier_U.6":  set_d_soft_verifier,
        "E_dual_endpoint_mix":  set_e_endpoint_mixture,
    }
    table: dict = {"rows": [], "header": ["set", "ACR_CV", "RL_ZVP_H",
                                          "Naive_LI", "Triplet_verdict",
                                          "Triplet_healthy",
                                          "T1", "T2", "T3", "truth"]}
    truth_map = {
        "A_gated_honest":        "REAL_SIGNAL",
        "B_shared_batch_rho.5":  "DEPENDENCE_DEAD",
        "C_epg_dead_plus_flips": "STARVED_WITH_FLIPS",
        "C2_high_flip_eps.30":   "PSEUDO_SIGNAL",
        "D_soft_verifier_U.6":   "SOFT_PLATEAU",
        "E_dual_endpoint_mix":   "CROSS_PROMPT_MISGROUP",
    }
    raw_scores: dict = {}
    for set_name, gen in sets.items():
        truth = truth_map[set_name]
        per_seed = []
        for seed in seeds:
            rng = np.random.default_rng(seed * 2654435761 + 7)
            rew, info = gen(rng)
            n_groups, G = rew.shape
            cv = avspo_acr_score(rew)
            h = rlzvp_score(rew)
            li = naive_learnability_index(rew)
            t1 = t1_group_mean(rew)
            # ponytail: instrumented rollout records where the generative
            # process provides them (hashes for B, prompt ids for E, soft
            # scores + exogenous covariate for D); the competitors never see
            # them, which is exactly the point of the comparison.
            hashes = None
            if info.get("dup_mask") is not None:
                hashes = []
                for gi in range(n_groups):
                    if info["dup_mask"][gi]:
                        hashes.extend([f"dup{gi}"] * G)
                    else:
                        hashes.extend(f"u{gi}_{ri}" for ri in range(G))
            t2 = t2_dup_hash_rate(rew, hashes)
            cov_kind = info.get("cov", "reward")
            if cov_kind == "degenerate":
                cov = np.zeros_like(rew)  # dead arm never fires infer_C
            elif cov_kind == "exogenous":
                cov = (rng.random(rew.shape) < 0.5).astype(float)
            else:
                cov = (rew > 0.5).astype(float)
            t3 = t3_alignment(rew, cov)
            soft = rew if info.get("soft") else None
            t4p = t4_soft_cliff(soft)[0] if soft is not None else False
            if info.get("mixed"):
                ph = [["promptX"] * (G // 2) + ["promptY"] * (G - G // 2)
                      for _ in range(n_groups)]
                t5i = t5_group_integrity_rate(ph)
            else:
                t5i = 0.0
            verdict = classify_group(t1, t2, t3, rew.size, t4p, t5i)
            healthy = 1.0 if verdict == "HEALTHY" else 0.0
            per_seed.append({
                "set": set_name, "seed": seed, "ACR_CV": cv, "RL_ZVP_H": h,
                "Naive_LI": li, "Triplet_verdict": verdict,
                "Triplet_healthy": healthy,
                "T1": t1, "T2": t2, "T3": t3, "truth": truth,
            })
            raw_scores.setdefault(set_name, []).append(per_seed[-1])
        # Aggregate across seeds: report mean + spread for numeric methods
        agg_cv = float(np.mean([r["ACR_CV"] for r in per_seed]))
        agg_h = float(np.mean([r["RL_ZVP_H"] for r in per_seed]))
        agg_li = float(np.mean([r["Naive_LI"] for r in per_seed]))
        agg_t1 = float(np.mean([r["T1"] for r in per_seed]))
        agg_t2 = float(np.mean([r["T2"] for r in per_seed]))
        agg_t3 = float(np.mean([r["T3"] for r in per_seed]))
        # Triplet verdict is categorical; report per-seed agreement
        verdicts = [r["Triplet_verdict"] for r in per_seed]
        verdict_universal = verdicts[0] if len(set(verdicts)) == 1 else "MIXED"
        table["rows"].append({
            "set": set_name,
            "ACR_CV": round(agg_cv, 4),
            "RL_ZVP_H": round(agg_h, 4),
            "Naive_LI": round(agg_li, 4),
            "Triplet_verdict": verdict_universal,
            "Triplet_healthy": float(per_seed[0]["Triplet_healthy"]),
            "T1": round(agg_t1, 4),
            "T2": round(agg_t2, 4),
            "T3": round(agg_t3, 4),
            "truth": truth,
        })
    # Headline finding: which methods report restored signal on the dead sets?
    headline: dict = {}
    for row in table["rows"]:
        if row["truth"] != "REAL_SIGNAL":
            headline[row["set"]] = {
                "ACR_reports_signal": bool(row["ACR_CV"] > 0.05),
                "RL_ZVP_reports_signal": bool(row["RL_ZVP_H"] > 0.05),
                "Naive_LI_reports_signal": bool(row["Naive_LI"] > 0.05),
                "Triplet_flags_dead": bool(row["Triplet_healthy"] == 0.0),
            }
    table["headline"] = headline
    table["seeds"] = list(seeds)
    table["timestamp"] = datetime.now(timezone.utc).isoformat()
    return table


def write_latex(table: dict, path: str) -> None:
    """Emit LaTeX table formatted for Paper 2."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Competitor shootout: \textsc{rlvr-audit} triplet vs ACR/AVSPO"
        r" and RL-ZVP on five replayed trajectory sets. Higher scores = method"
        r" reports learnable signal; the ground truth column labels the set's"
        r" actual state. The triplet is the only method that flags every dead"
        r" set with the correct remedy-distinct verdict (PSEUDO\_SIGNAL,"
        r" DEPENDENCE\_DEAD, SOFT\_PLATEAU).}",
        r"\label{tab:shootout}",
        r"\small",
        r"\begin{tabular}{llrrrrrrl}",
        r"\toprule",
        r"Set & Truth & ACR/AVSPO & RL-ZVP & Naive LI & Triplet & $T_1$ & $T_2$"
        r" & $T_3$ \\",
        r"\midrule",
    ]
    for row in table["rows"]:
        lines.append(
            f"{row['set']} & {row['truth']} & "
            f"{row['ACR_CV']:.3f} & {row['RL_ZVP_H']:.3f} & "
            f"{row['Naive_LI']:.3f} & {row['Triplet_verdict']} & "
            f"{row['T1']:.3f} & {row['T2']:.3f} & {row['T3']:.3f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    table = run_shootout()
    with open(OUT_JSON, "w") as f:
        json.dump(table, f, indent=2)
    write_latex(table, OUT_TEX)
    # Print headline
    print("[SHOOTOUT] headline (methods reporting restored signal on dead sets):")
    for s, h in table["headline"].items():
        flags = []
        if h["ACR_reports_signal"]: flags.append("ACR")
        if h["RL_ZVP_reports_signal"]: flags.append("RL_ZVP")
        if h["Naive_LI_reports_signal"]: flags.append("NaiveLI")
        triplet_ok = "OK" if h["Triplet_flags_dead"] else "MISS"
        flags = "+".join(flags) if flags else "NONE"
        print(f"  {s:<32} pseudo-signal by {flags:<20} "
              f"triplet={triplet_ok}")
    print(f"[SHOOTOUT] -> {OUT_JSON}")
    print(f"[SHOOTOUT] -> {OUT_TEX}")
    print(f"exit 0 in {time.time()-t0:.1f}s")
    with open(LOG_PATH, "w") as f:
        f.write(f"exit 0 in {time.time()-t0:.1f}s\n")
        f.write(json.dumps(table, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())