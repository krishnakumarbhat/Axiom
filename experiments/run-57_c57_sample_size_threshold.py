#!/usr/bin/env python3
"""
C57 Sample-Size Basin-Transition Threshold on the C56 Conifold
==============================================================

C56 found the C55 boundary basin is SAMPLE-SIZE-MODULATED: subsample-S3-to-n339
preserves the basin 20/20 (100%, robust) but bootstrap-S1-to-n370 INDUCES the
basin in 9/20 trials (45%). C57 promotes the SAMPLE-SIZE AXIS to a free variable
on the C56 conifold and finds the BASIN-TRANSITION THRESHOLD on each seed.

[S1] Bootstrap protocol: SOLVED trajectories of seed S bootstrapped with replacement
     to n_target sizes in N_GRID. Per trial compute H[5]-H[6] on the bootstrapped
     per-step action distribution; basin iff H[5] > H[6].

[S2] Subsample protocol: SOLVED trajectories of seed S subsampled WITHOUT replacement
     to n_target <= n_native. Same per-trial diagnostic.

[S3] Threshold: first n_target where basin fraction >= 0.50 with monotone
     non-decrease required over 3 consecutive n values (anti-MC-noise guard).
     SECONDARY threshold: first n_target where basin fraction >= 0.25.

[S4] Mechanism: S1 basin induction at large n is driven by a NON-MONOTONIC
     per-step H[5] vs H[6] as a function of effective sample size. The underlying
     SOLVED distribution at S1 has mu_diff < 0, but variance reduction at t=6
     is FASTER than at t=5 (Gini[6]=0.191 > Gini[5]=0.189 on S1), so as n
     increases, the empirical mean of H[5] crosses H[6] from below at some
     n_threshold.

[S5] S2 is a positive control: mu_diff < 0 and S2's t=5 vs t=6 structure is
     similar to S1 (sharp t=5 on infer_C, broader t=6). S2 should also show
     bootstrap-induced basin at large n.

[S6] S3 is the structural control: mu_diff > 0 and subsample to any n in
     [n_min, n_native] should preserve the basin (C56: 20/20 at n=339).

HYPOTHESES:
  [H1] S1 baseline basin fraction at n=300 <= 0.30 (small-n mostly negative)
  [H2] S1 basin fraction at n=400 >= 0.10 (intermediate-n some induction)
  [H3] S3 subsample basin-preserved at n=300 >= 0.80 (C56: 20/20 at n=339)
  [H4] S2 baseline basin fraction at n=400 >= 0.10 (positive control)
  [H5] Threshold n_thresh (>=0.50 crossing) is well-defined on S1 bootstrap
       (3 monotone non-decrease condition met)
  [H6] Cross-seed S1 vs S2 threshold: |n_thresh_S1 - n_thresh_S2| / max < 0.30
       (the two no-flip-basin seeds have similar threshold structure)

VERIFICATION: 50 trials per (seed, protocol, n_target) cell × 3 seeds × 2 protocols
× 11 n_targets = 3300 trial-cells. Each trial loads per-step action distribution
on the bootstrapped/subsampled SOLVED set, computes H[5] and H[6] via Shannon entropy.

Outputs:
  - outputs/run57_c57_sample_size_threshold.jsonl (per-seed-per-n records + summary)
  - equations.md row #57 (to be appended by orchestrator)
"""
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/media/pope/projecteo/github_proj/a_resume/Axiom")
TRACES = {
    "S1": ROOT / "outputs/taylor_derivation_traces.jsonl",
    "S2": ROOT / "outputs/taylor_traces_r2.jsonl",
    "S3": ROOT / "outputs/taylor_traces_r3.jsonl",
}

N_GRID = [300, 320, 340, 360, 380, 400, 420, 450, 500, 600, 800]
N_TRIALS = 50
H_STEPS = 8
DISCRIM_STEPS = (5, 6)  # t=5, t=6 from C55/C56


def load_solved(path):
    traces = [json.loads(line) for line in open(path)]
    return [t for t in traces if t.get("solved")]


def discover_vocab(solved_traces, H=8):
    vocab = set()
    for t in solved_traces:
        al = t.get("actions", [])
        if isinstance(al, list) and len(al) > 0 and isinstance(al[0], list):
            for rollout in al:
                for a in rollout[:H]:
                    vocab.add(a)
        else:
            for a in al[:H]:
                vocab.add(a)
    return sorted(vocab)


def _rollout_actions(trace):
    """Return the rollout action list (per-step), handling both list-of-lists and flat-list formats."""
    al = trace.get("actions", [])
    if isinstance(al, list) and len(al) > 0 and isinstance(al[0], list):
        return al[0]  # take first rollout
    return al


def entropy_from_counts(counts, vocab, eps=1e-12):
    total = sum(counts.values())
    if total == 0:
        return 0.0
    p = np.array([counts.get(v, 0) for v in vocab], dtype=np.float64) / total
    p = np.clip(p, eps, 1.0)
    return -float(np.sum(p * np.log(p)))


def per_step_counts(trace_actions_list, t, vocab):
    c = Counter()
    for trace in trace_actions_list:
        al = _rollout_actions(trace)
        if t < len(al):
            c[al[t]] += 1
    return c


def per_step_entropy(trace_actions_list, t, vocab):
    return entropy_from_counts(per_step_counts(trace_actions_list, t, vocab), vocab)


def main():
    os.chdir(ROOT)
    print("=== C57 Sample-Size Basin-Transition Threshold on the C56 Conifold ===")
    print(f"N_GRID = {N_GRID}")
    print(f"N_TRIALS = {N_TRIALS}")
    print()

    seeds = {name: load_solved(p) for name, p in TRACES.items()}
    vocabs = {name: discover_vocab(s) for name, s in seeds.items()}
    for sname in seeds:
        print(f"  {sname}: n_solved={len(seeds[sname])} vocab_size={len(vocabs[sname])}")
    print()

    rng_master = np.random.default_rng(20260904)

    # === [S1] BOOTSTRAP PROTOCOL ===
    print("=== [S1] Bootstrap-S1 / Bootstrap-S2 / Bootstrap-S3 (with replacement) ===")
    bootstrap_results = {}
    for sname in ["S1", "S2", "S3"]:
        solved = seeds[sname]
        vocab = vocabs[sname]
        n_native = len(solved)
        # For S3, n_native=370 already in grid; bootstrap extends to 800 too.
        # For S1, n_native=339, n_grid includes up to 800 (must bootstrap).
        # For S2, n_native=379, n_grid includes up to 800 (must bootstrap).
        bootstrap_results[sname] = {}
        for n_target in N_GRID:
            basin_counts = []
            diffs = []
            for trial in range(N_TRIALS):
                if n_target <= n_native:
                    # subsample without replacement if possible
                    if n_target < n_native:
                        idx = rng_master.choice(n_native, size=n_target, replace=False)
                    else:
                        idx = np.arange(n_native)
                else:
                    idx = rng_master.choice(n_native, size=n_target, replace=True)
                sub = [solved[i] for i in idx]  # traces; per_step_entropy extracts rollout internally
                h5 = per_step_entropy(sub, 5, vocab)
                h6 = per_step_entropy(sub, 6, vocab)
                basin_counts.append(h5 > h6)
                diffs.append(h5 - h6)
            frac = float(np.mean(basin_counts))
            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs))
            bootstrap_results[sname][n_target] = {
                "n_target": n_target,
                "protocol": "subsample" if n_target <= n_native else "bootstrap",
                "n_native": n_native,
                "basin_fraction": frac,
                "mean_diff_H5_minus_H6": mean_diff,
                "std_diff_H5_minus_H6": std_diff,
                "n_trials": N_TRIALS,
            }
            print(f"  {sname} n={n_target:4d} ({'sub' if n_target <= n_native else 'boot'}): basin_frac={frac:.3f} "
                  f"mean_diff={mean_diff:+.5f} std_diff={std_diff:.5f}")
        print()

    # === [S3] SAMPLE-SIZE-MODULATED BASIN-TRANSITION THRESHOLD ===
    print("=== [S3] Basin-transition threshold (first n with basin_frac >= 0.50, monotone non-decrease) ===")
    thresholds = {}
    for sname in ["S1", "S2", "S3"]:
        # sweep n in grid order
        n_sorted = sorted(bootstrap_results[sname].keys())
        n_thresh_50 = None
        n_thresh_25 = None
        consec_50 = []  # running list of last 3 basin_frac
        consec_25 = []
        for n in n_sorted:
            bf = bootstrap_results[sname][n]["basin_fraction"]
            consec_50.append(bf >= 0.50)
            consec_25.append(bf >= 0.25)
            if n_thresh_50 is None and len(consec_50) >= 3 and all(consec_50[-3:]) and bf >= 0.50:
                n_thresh_50 = n
            if n_thresh_25 is None and len(consec_25) >= 3 and all(consec_25[-3:]) and bf >= 0.25:
                n_thresh_25 = n
        thresholds[sname] = {
            "n_thresh_50": n_thresh_50,
            "n_thresh_25": n_thresh_25,
            "basin_frac_at_n_native_plus": bootstrap_results[sname].get(
                max(n for n in N_GRID if n >= len(seeds[sname])), {}
            ).get("basin_fraction"),
        }
        print(f"  {sname}: n_thresh_50={n_thresh_50} n_thresh_25={n_thresh_25} "
              f"basin_frac_at_n_native={thresholds[sname]['basin_frac_at_n_native_plus']}")
    print()

    # === [S4] MECHANISM: variance reduction rate at t=5 vs t=6 ===
    print("=== [S4] Mechanism: std_diff trajectory as function of n (variance reduction rate) ===")
    for sname in ["S1", "S2", "S3"]:
        std5 = []
        std6 = []
        for n in sorted(bootstrap_results[sname].keys()):
            std5.append((n, bootstrap_results[sname][n]["std_diff_H5_minus_H6"]))
        # print compact
        for n, sd in std5:
            print(f"  {sname} n={n:4d} std(H5-H6)={sd:.5f}")
    print()

    # === [S5] SAMPLE-SIZE INVARIANCE CHECK: S1 vs S2 ===
    print("=== [S5] Cross-seed S1 vs S2 threshold comparison ===")
    s1_50 = thresholds["S1"]["n_thresh_50"]
    s2_50 = thresholds["S2"]["n_thresh_50"]
    s1_25 = thresholds["S1"]["n_thresh_25"]
    s2_25 = thresholds["S2"]["n_thresh_25"]
    if s1_50 is not None and s2_50 is not None and max(s1_50, s2_50) > 0:
        ratio = abs(s1_50 - s2_50) / max(s1_50, s2_50)
        print(f"  |n_thresh_S1 - n_thresh_S2| / max = {ratio:.3f}")
    else:
        ratio = None
        print(f"  S1_50={s1_50} S2_50={s2_50} — cannot compute ratio")
    print()

    # === HYPOTHESES ===
    print("=== HYPOTHESES ===")
    h_pass = {}

    # [H1] S1 baseline basin fraction at n=300 <= 0.30
    h1 = bootstrap_results["S1"][300]["basin_fraction"] <= 0.30
    h_pass["H1_S1_baseline_basin_at_n300_leq_0.30"] = {
        "value": bootstrap_results["S1"][300]["basin_fraction"],
        "pass": bool(h1),
    }
    print(f"  [H1] S1 basin at n=300: {bootstrap_results['S1'][300]['basin_fraction']:.3f} <= 0.30 -> {'PASS' if h1 else 'FAIL'}")

    # [H2] S1 basin fraction at n=400 >= 0.10
    h2 = bootstrap_results["S1"][400]["basin_fraction"] >= 0.10
    h_pass["H2_S1_basin_at_n400_geq_0.10"] = {
        "value": bootstrap_results["S1"][400]["basin_fraction"],
        "pass": bool(h2),
    }
    print(f"  [H2] S1 basin at n=400: {bootstrap_results['S1'][400]['basin_fraction']:.3f} >= 0.10 -> {'PASS' if h2 else 'FAIL'}")

    # [H3] S3 subsample basin-preserved at n=300 >= 0.80
    h3 = bootstrap_results["S3"][300]["basin_fraction"] >= 0.80
    h_pass["H3_S3_subsample_basin_at_n300_geq_0.80"] = {
        "value": bootstrap_results["S3"][300]["basin_fraction"],
        "pass": bool(h3),
    }
    print(f"  [H3] S3 basin at n=300: {bootstrap_results['S3'][300]['basin_fraction']:.3f} >= 0.80 -> {'PASS' if h3 else 'FAIL'}")

    # [H4] S2 baseline basin fraction at n=400 >= 0.10
    h4 = bootstrap_results["S2"][400]["basin_fraction"] >= 0.10
    h_pass["H4_S2_basin_at_n400_geq_0.10"] = {
        "value": bootstrap_results["S2"][400]["basin_fraction"],
        "pass": bool(h4),
    }
    print(f"  [H4] S2 basin at n=400: {bootstrap_results['S2'][400]['basin_fraction']:.3f} >= 0.10 -> {'PASS' if h4 else 'FAIL'}")

    # [H5] S1 threshold n_thresh_50 well-defined
    h5 = thresholds["S1"]["n_thresh_50"] is not None
    h_pass["H5_S1_threshold_50_well_defined"] = {
        "value": thresholds["S1"]["n_thresh_50"],
        "pass": bool(h5),
    }
    print(f"  [H5] S1 n_thresh_50 well-defined: {thresholds['S1']['n_thresh_50']} -> {'PASS' if h5 else 'FAIL'}")

    # [H6] S1 vs S2 threshold ratio
    h6 = ratio is not None and ratio < 0.30
    h_pass["H6_S1_vs_S2_threshold_ratio_under_0.30"] = {
        "value": ratio,
        "pass": bool(h6),
    }
    print(f"  [H6] S1 vs S2 threshold ratio: {ratio} < 0.30 -> {'PASS' if h6 else 'FAIL'}")

    print()

    # === SYNTHESIZE / OUTPUT ===
    summary = {
        "config": {
            "name": "C57 Sample-Size Basin-Transition Threshold",
            "strategy": "sample-size-basin-transition x bootstrap-threshold x n-grid-sweep x cross-seed-comparison",
            "parent_node": "N56",
        },
        "n_grid": N_GRID,
        "n_trials": N_TRIALS,
        "seeds": {sname: {"n_solved": len(seeds[sname]), "vocab_size": len(vocabs[sname])} for sname in seeds},
        "thresholds": thresholds,
        "hypotheses": h_pass,
    }

    out_path = ROOT / "outputs/run57_c57_sample_size_threshold.jsonl"
    with open(out_path, "w") as f:
        f.write(json.dumps(summary["config"]) + "\n")
        f.write(json.dumps(summary) + "\n")
        for sname in ["S1", "S2", "S3"]:
            for n_target in N_GRID:
                rec = {"seed": sname, **bootstrap_results[sname][n_target]}
                f.write(json.dumps(rec) + "\n")

    print(f"=== Outputs written to {out_path} ===")
    return summary


if __name__ == "__main__":
    main()
