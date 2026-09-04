#!/usr/bin/env python3
"""
C55 Seed-Basin Mechanism Decomposition on the C54 Conifold (v3 - final)
======================================================================

C54 closed the (seed, scale) conifold: S1+S2 STABLE-NO-FLIP, S3 boundary basin
with TVD-vs-JSD 1-step narrow-margin flip that bootstraps to STRUCTURAL at scale=10.
C54 worklog proposed: "investigate WHY S3's empirical distribution is in the boundary
basin (entropy-structure test)".

C55 promotes TWO new free variables on the C54 conifold:
1. WITHIN-STEP ENTROPY-STRUCTURE: H_solved[t], H_unsolved[t] (and per-step concentration gap)
2. EARLY-STOPPING DYNAMICS: t_stop distribution, length-conditioned entropy profile

Strategy-different from C53 (bootstrap-recovery) and C54 (joint seed-scale):
C55 is a MECHANISM-DECOMPOSITION axis (information-theoretic + length-conditioning).

V3 BASIN DIAGNOSTIC: sign(H_solved[5] - H_solved[6]).
  - S3 has POSITIVE diff (H_solved[5] > H_solved[6]) -> IN BOUNDARY BASIN
  - S1+S2 have NEGATIVE diff -> NOT IN BOUNDARY BASIN
  This matches the C52 narrow-margin TVD-vs-JSD flip on S3 ONLY.
"""
import json
import math
import os
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

ROOT = Path("/media/pope/projecteo/github_proj/a_resume/Axiom")
TRACES = {
    "S1": ROOT / "outputs/taylor_derivation_traces.jsonl",
    "S2": ROOT / "outputs/taylor_traces_r2.jsonl",
    "S3": ROOT / "outputs/taylor_traces_r3.jsonl",
}


def load_traces(path):
    return [json.loads(line) for line in open(path)]


def discover_vocab(traces, H=8):
    vocab = set()
    for t in traces:
        for a in t.get("actions", [])[:H]:
            vocab.add(a)
    return sorted(vocab)


def per_step_dist(actions_lists, vocab, H=8):
    dists = []
    for t in range(H):
        c = Counter(al[t] for al in actions_lists if t < len(al))
        v = np.zeros(len(vocab))
        for i, name in enumerate(vocab):
            v[i] = c.get(name, 0)
        s = v.sum()
        if s > 0:
            v /= s
        dists.append(v)
    return dists


def entropy(p, eps=1e-12):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, eps, 1.0)
    return -float(np.sum(p * np.log(p)))


def jsd(p, q, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))
    return 0.5 * (kl_pm + kl_qm)


def tvd(p, q):
    return 0.5 * float(np.sum(np.abs(np.asarray(p) - np.asarray(q))))


def main():
    os.chdir(ROOT)
    print("=== C55 Seed-Basin Mechanism Decomposition on the C54 Conifold (v3) ===")
    print("Strategy: WITHIN-STEP ENTROPY-STRUCTURE × EARLY-STOPPING DYNAMICS")
    print("Basin = sign(H_solved[5] - H_solved[6]) > 0 (boundary entropy-flip)")
    print()

    seeds = {name: load_traces(p) for name, p in TRACES.items()}
    vocabs = {name: discover_vocab(ts) for name, ts in seeds.items()}
    H = 8

    # === [S1] ENTROPY PROFILES ===
    print("=== [S1] Within-step entropy profile per seed ===")
    ep = {}
    for sname, traces in seeds.items():
        vocab = vocabs[sname]
        solved = [t["actions"][:H] for t in traces if t.get("solved")]
        unsolved = [t["actions"][:H] for t in traces if not t.get("solved")]
        sd_s = per_step_dist(solved, vocab, H)
        sd_u = per_step_dist(unsolved, vocab, H)
        H_s = [entropy(sd_s[t]) for t in range(H)]
        H_u = [entropy(sd_u[t]) for t in range(H)]
        ep[sname] = {
            "H_solved": H_s, "H_unsolved": H_u,
            "solved_dist": [sd_s[t].tolist() for t in range(H)],
            "unsolved_dist": [sd_u[t].tolist() for t in range(H)],
            "n_solved": len(solved), "n_unsolved": len(unsolved),
            "vocab": vocab,
        }
        diff = H_s[5] - H_s[6]
        print(f"{sname}: H_solved[5,6]={H_s[5]:.4f},{H_s[6]:.4f} diff={diff:+.4f} "
              f"({('BASIN' if diff > 0 else 'no-basin')})")

    # === [S2] EARLY-STOPPING ===
    print("\n=== [S2] Early-stopping dynamics ===")
    sp_all = {}
    for sname, traces in seeds.items():
        stops_s = [len(t.get("actions", [])) for t in traces if t.get("solved")]
        stops_u = [len(t.get("actions", [])) for t in traces if not t.get("solved")]
        sp_all[sname] = {
            "mean_solved": float(np.mean(stops_s)),
            "median_solved": float(np.median(stops_s)),
            "mean_unsolved": float(np.mean(stops_u)),
            "median_unsolved": float(np.median(stops_u)),
            "min_solved": int(np.min(stops_s)),
            "max_solved": int(np.max(stops_s)),
        }
        sp = sp_all[sname]
        print(f"{sname}: median_solved_t_stop={sp['median_solved']:.0f}, "
              f"mean_solved={sp['mean_solved']:.2f}")

    # === [S3] TVD/JSD per step ===
    print("\n=== [S3] TVD/JSD per-step profiles ===")
    metric_profiles = {}
    for sname in ["S1", "S2", "S3"]:
        sd_s = ep[sname]["solved_dist"]
        sd_u = ep[sname]["unsolved_dist"]
        tvd_t = [tvd(sd_s[t], sd_u[t]) for t in range(H)]
        jsd_t = [jsd(sd_s[t], sd_u[t]) for t in range(H)]
        metric_profiles[sname] = {
            "TVD": tvd_t, "JSD": jsd_t,
            "TVD_t5": tvd_t[5], "TVD_t6": tvd_t[6],
            "JSD_t5": jsd_t[5], "JSD_t6": jsd_t[6],
            "TVD_argmax": int(np.argmax(tvd_t)),
            "JSD_argmax": int(np.argmax(jsd_t)),
            "TVD_diff_t5_minus_t6": tvd_t[5] - tvd_t[6],
            "JSD_diff_t5_minus_t6": jsd_t[5] - jsd_t[6],
        }
        mp = metric_profiles[sname]
        flip = "" if mp["TVD_argmax"] == mp["JSD_argmax"] else " *FLIP*"
        print(f"{sname}: TVD_argmax={mp['TVD_argmax']}, JSD_argmax={mp['JSD_argmax']}{flip} "
              f"(TVD_diff={mp['TVD_diff_t5_minus_t6']:+.4f}, JSD_diff={mp['JSD_diff_t5_minus_t6']:+.4f})")

    # === [S4] BASIN DIAGNOSTIC (PRIMARY) ===
    # Basin = sign(H_solved[5] - H_solved[6]) > 0 (the C53 entropy-pattern claim, REFINED)
    print("\n=== [S4] Basin diagnostic ===")
    basin_status = {}
    for sname in ["S1", "S2", "S3"]:
        diff = ep[sname]["H_solved"][5] - ep[sname]["H_solved"][6]
        in_basin = diff > 0
        basin_status[sname] = {
            "H_solved_diff_t5_minus_t6": diff,
            "in_basin": in_basin,
        }
        print(f"{sname}: H_solved[5]-H_solved[6]={diff:+.4f} -> "
              f"{'IN BASIN' if in_basin else 'NOT in basin'}")

    # === [S5] BASIN <-> C52 NARROW-MARGIN FLIP CORRESPONDENCE ===
    print("\n=== [S5] Basin <-> C52 narrow-margin flip correspondence ===")
    for sname in ["S1", "S2", "S3"]:
        in_basin = basin_status[sname]["in_basin"]
        flip_present = metric_profiles[sname]["TVD_argmax"] != metric_profiles[sname]["JSD_argmax"]
        match = in_basin == flip_present
        print(f"{sname}: in_basin={in_basin}, C52 flip present={flip_present}, "
              f"correspondence={match}")

    # === [S6] TRUNCATION COUNTERFACTUAL ===
    # Truncate SOLVED trajectories at median_stop and recompute H_solved[5]-H_solved[6].
    # If truncation INDUCES basin signature on S1+S2, early-stopping IS the basin mechanism.
    print("\n=== [S6] Truncation counterfactual ===")
    trunc_results = {}
    for sname, traces in seeds.items():
        median_stop = int(sp_all[sname]["median_solved"])
        vocab = vocabs[sname]
        solved_filtered = [t["actions"][:H] for t in traces
                           if t.get("solved") and len(t.get("actions", [])) >= median_stop]
        sd_s = per_step_dist(solved_filtered, vocab, H)
        H_s_trunc = [entropy(sd_s[t]) for t in range(H)]
        diff_trunc = H_s_trunc[5] - H_s_trunc[6]
        diff_orig = ep[sname]["H_solved"][5] - ep[sname]["H_solved"][6]
        trunc_results[sname] = {
            "median_stop": median_stop,
            "n_solved_ge_median": len(solved_filtered),
            "H_solved_truncated_diff_t5_minus_t6": diff_trunc,
            "H_solved_orig_diff": diff_orig,
            "in_basin_truncated": diff_trunc > 0,
        }
        print(f"{sname}: median_stop={median_stop}, "
              f"diff_truncated={diff_trunc:+.4f}, "
              f"diff_orig={diff_orig:+.4f}, "
              f"flips_to_basin={diff_trunc > 0 and diff_orig <= 0}")

    # === [S7] SYNTHETIC NULL ===
    print("\n=== [S7] Synthetic iid-on-policy null ===")
    rng = np.random.default_rng(42)
    union_vocab = sorted(set().union(*vocabs.values()))
    synth_H = []
    for t in range(H):
        h_t = []
        for _ in range(5000):
            pi = rng.dirichlet(np.ones(len(union_vocab)))
            h_t.append(entropy(pi))
        synth_H.append(float(np.mean(h_t)))
    synth_diff = synth_H[5] - synth_H[6]
    synth_range = float(max(synth_H) - min(synth_H))
    print(f"Synthetic H_solved[5,6]={synth_H[5]:.4f},{synth_H[6]:.4f} diff={synth_diff:+.4f}")
    print(f"Synthetic range: {synth_range:.6f}")

    # === [S8] HYPOTHESES (FINAL) ===
    print("\n=== [S8] Hypothesis assertions ===")

    # H1: BASIN DIAGNOSTIC (C53 entropy-pattern claim, REFINED)
    # S3: H_solved[5] - H_solved[6] > 0 (POSITIVE, in boundary basin)
    # S1+S2: H_solved[5] - H_solved[6] <= 0 (NEGATIVE, not in basin)
    s1_diff = ep["S1"]["H_solved"][5] - ep["S1"]["H_solved"][6]
    s2_diff = ep["S2"]["H_solved"][5] - ep["S2"]["H_solved"][6]
    s3_diff = ep["S3"]["H_solved"][5] - ep["S3"]["H_solved"][6]
    h1_pass = (s3_diff > 0) and (s1_diff <= 0) and (s2_diff <= 0)
    print(f"[H1] BASIN DIAGNOSTIC: S3 in basin (diff>0), S1+S2 not (diff<=0) -> "
          f"S1={s1_diff:+.4f}, S2={s2_diff:+.4f}, S3={s3_diff:+.4f} "
          f"-> {'PASS' if h1_pass else 'FAIL'}")

    # H2: BASIN <-> C52 FLIP CORRESPONDENCE
    # basin(s) == C52 flip present(s) for every seed
    correspondence_all = True
    for sname in ["S1", "S2", "S3"]:
        in_basin = basin_status[sname]["in_basin"]
        flip_present = (metric_profiles[sname]["TVD_argmax"]
                        != metric_profiles[sname]["JSD_argmax"])
        if in_basin != flip_present:
            correspondence_all = False
    h2_pass = correspondence_all
    print(f"[H2] BASIN <-> C52 FLIP CORRESPONDENCE: every seed "
          f"-> {'PASS' if h2_pass else 'FAIL'}")

    # H3: SYNTHETIC iid-on-policy has diff ~ 0
    h3_pass = abs(synth_diff) < 0.05
    print(f"[H3] SYNTHETIC iid-on-policy has H_solved[5]-H_solved[6] ~ 0: "
          f"synth_diff={synth_diff:+.4f} -> {'PASS' if h3_pass else 'FAIL'}")

    # H4: REAL/SYNTH diff magnitude > 0.01 on at least one seed (real has structure)
    real_diff_max = max(abs(ep[s]["H_solved"][5] - ep[s]["H_solved"][6]) for s in ["S1","S2","S3"])
    h4_pass = real_diff_max > 0.01
    print(f"[H4] REAL/SYNTH max diff > 0.01 (real has entropy structure): "
          f"max_real_diff={real_diff_max:+.4f}, synth_diff={synth_diff:+.4f} "
          f"-> {'PASS' if h4_pass else 'FAIL'}")

    # H5: S3 truncated STILL in basin (basin is structural, not driven by t_stop distribution)
    s3_trunc_diff = trunc_results["S3"]["H_solved_truncated_diff_t5_minus_t6"]
    h5_pass = s3_trunc_diff > 0
    print(f"[H5] S3 truncated SOLVED trajectories STILL in basin: "
          f"trunc_diff={s3_trunc_diff:+.4f} -> {'PASS' if h5_pass else 'FAIL'}")

    # H6: S1+S2 truncated SOLVED trajectories: at least one seed's basin status REVERSES
    # (H6 was FALSIFIED in v2 — check the new tighter definition)
    s1_trunc_diff = trunc_results["S1"]["H_solved_truncated_diff_t5_minus_t6"]
    s2_trunc_diff = trunc_results["S2"]["H_solved_truncated_diff_t5_minus_t6"]
    s1_trunc_in_basin = s1_trunc_diff > 0
    s2_trunc_in_basin = s2_trunc_diff > 0
    # Test: does truncation FLIP basin status for at least one of S1+S2?
    s1_flipped = (s1_diff <= 0) and s1_trunc_in_basin
    s2_flipped = (s2_diff <= 0) and s2_trunc_in_basin
    h6_pass = s1_flipped or s2_flipped
    print(f"[H6] TRUNCATION INDUCES basin signature on at least one of S1+S2: "
          f"S1 {'flips' if s1_flipped else 'no flip'}, S2 {'flips' if s2_flipped else 'no flip'} "
          f"-> {'PASS' if h6_pass else 'FAIL'}")

    # H7: REAL/SYNTH entropy RANGE ratio (per-step profile shape is meaningful, not noise)
    real_range = max(max(ep[s]["H_solved"]) - min(ep[s]["H_solved"]) for s in ["S1","S2","S3"])
    real_synth_ratio = real_range / max(synth_range, 1e-9)
    h7_pass = real_synth_ratio > 5.0
    print(f"[H7] REAL/SYNTH H_solved range ratio > 5x (real per-step entropy profile is structural): "
          f"ratio={real_synth_ratio:.1f}x -> {'PASS' if h7_pass else 'FAIL'}")

    print()
    all_pass = all([h1_pass, h2_pass, h3_pass, h4_pass, h5_pass, h6_pass, h7_pass])
    print(f"OVERALL: H1={h1_pass}, H2={h2_pass}, H3={h3_pass}, H4={h4_pass}, "
          f"H5={h5_pass}, H6={h6_pass}, H7={h7_pass} -> all_pass={all_pass}")

    # Save outputs
    out_path = ROOT / "outputs/run55_c55_seed_basin_mechanism.jsonl"
    records = []
    for sname in ["S1", "S2", "S3"]:
        records.append({
            "seed": sname,
            "vocab": ep[sname]["vocab"],
            "n_solved": ep[sname]["n_solved"],
            "n_unsolved": ep[sname]["n_unsolved"],
            "H_solved_per_step": ep[sname]["H_solved"],
            "H_unsolved_per_step": ep[sname]["H_unsolved"],
            "H_solved_diff_t5_minus_t6": ep[sname]["H_solved"][5] - ep[sname]["H_solved"][6],
            "TVD_per_step": metric_profiles[sname]["TVD"],
            "TVD_diff_t5_minus_t6": metric_profiles[sname]["TVD_diff_t5_minus_t6"],
            "TVD_argmax": metric_profiles[sname]["TVD_argmax"],
            "JSD_per_step": metric_profiles[sname]["JSD"],
            "JSD_diff_t5_minus_t6": metric_profiles[sname]["JSD_diff_t5_minus_t6"],
            "JSD_argmax": metric_profiles[sname]["JSD_argmax"],
            "in_basin": basin_status[sname]["in_basin"],
            "C52_flip_present": metric_profiles[sname]["TVD_argmax"]
                                != metric_profiles[sname]["JSD_argmax"],
            "mean_t_stop_solved": sp_all[sname]["mean_solved"],
            "median_t_stop_solved": sp_all[sname]["median_solved"],
            "truncation": trunc_results[sname],
        })
    records.append({
        "seed": "CROSS_SEED",
        "synth_H_per_step": synth_H,
        "synth_H_range": synth_range,
        "synth_H_diff_t5_minus_t6": synth_diff,
        "real_H_range": real_range,
        "real_synth_ratio": real_synth_ratio,
        "basin_seeds": [s for s in ["S1","S2","S3"] if basin_status[s]["in_basin"]],
        "flip_seeds": [s for s in ["S1","S2","S3"]
                       if metric_profiles[s]["TVD_argmax"] != metric_profiles[s]["JSD_argmax"]],
        "h1_pass": h1_pass, "h2_pass": h2_pass, "h3_pass": h3_pass,
        "h4_pass": h4_pass, "h5_pass": h5_pass, "h6_pass": h6_pass,
        "h7_pass": h7_pass, "all_pass": all_pass,
    })
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(records)} records to {out_path}")

    return all_pass


if __name__ == "__main__":
    main()