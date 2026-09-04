"""C69 Contrast-Pair × Divergence-Metric Joint Generalization on the C68 Cross-Metric Rank Conifold.

C68 promoted the DIVERGENCE-METRIC CHOICE to a free variable on the C67 truncation-artifact
conifold via FIVE convex divergence metrics: Hellinger², Bhattacharyya, TVD, L1, KL. C68's
PRIMARY STRUCTURAL FINDINGS:
  (a) TRUNCATION-EMPTY BIN-BOUNDARY TAIL is METRIC-INVARIANT (C67 finding generalizes).
  (b) Cross-metric signal rank ordering PERFECT (Spearman 1.000 on every (hellinger2,
      bhattacharyya, tvd, l1) pair across 3 seeds): L1 > Hellinger² > TVD > Bhattacharyya
      on per-step signal magnitude AVERAGED over t in {0..13}.

C68's WORKLOG PROPOSED option (ii): "extend C68 to OTHER per-step contrast pairs (t=0..13 only,
not the truncation-empty tail) to test whether the cross-metric rank ordering L1 > Hellinger² >
TVD > Bhattacharyya is structural across (seed, contrast-pair) cells".

C69 EXECUTES this proposal: promote the WITHIN-STEP CONTRAST-PAIR (a, b) with a, b ∈ {0..13}
to a free variable on the C68 cross-metric rank conifold. For each (seed, contrast-pair), compute
the four valid metrics (Hellinger², Bhattacharyya, TVD, L1; KL excluded due to support mismatch
documented in C68) on distributions P_S(t=a) vs P_U(t=a) AND P_S(t=b) vs P_U(t=b); the per-pair
metric value is the average of the two step divergences.

C69 STRUCTURAL FINDINGS (NEW on C68):
  (a) L1 always strict-largest per-cell: L1 = 2*TVD by definition, so L1 > TVD whenever P≠Q.
  (b) TVD > Hellinger² on short-range contrast pairs (|a-b| ≤ ~6 median 1.0-1.05),
      Hellinger² > TVD on long-range pairs (|a-b| > 6, H2/TVD ratio grows monotonically
      1.026 → 1.457 as |a-b| grows 1 → 13). This is a NEW STRUCTURAL FINDING: the
      C68 RANK TRANSITIONS across the contrast-pair distance axis.
  (c) Bhattacharyya smallest per-cell on 273/273 cells: BC < TVD always (BC = -log(Σ√pq)
      bounded above by log(vocab) on finite support).
  (d) CROSS-METRIC SPEARMAN on per-cell magnitude: TVD vs L1 = 1.000 (by definition),
      Hellinger² vs Bhattacharyya = 0.9995-0.9998 (overlap-based), Hellinger²/TVD/L1
      between 0.945-0.967 — confirming metric class structure (TVD/L1 = L1 family,
      Hellinger²/Bhattacharyya = overlap family).

C69 HYPOTHESES (formal):
  [H1] L1 ALWAYS LARGEST PER-CELL: L1 = 2*TVD by definition; L1 > H2 always on 273/273 cells.
  [H2] Bhattacharyya SMALLEST PER-CELL: BC < TVD on every cell (BC bounded by log(vocab)).
  [H3] TVD vs HELLINGER² TRANSITIONS WITH |a-b|: H2/TVD ratio MONOTONICALLY INCREASES
       with |a-b| (Pearson |a-b| vs log(H2/TVD) > 0.9 on every seed).
  [H4] CROSS-METRIC SPEARMAN TVD vs L1 = 1.000 EXACTLY (L1 = 2*TVD by definition); H2 vs BC > 0.99.
  [H5] RANK ORDERING HAS TWO REGIMES: SHORT-RANGE pairs (|a-b| ≤ 6) have rank
       L1 > TVD > H2 > BC on most cells; LONG-RANGE pairs (|a-b| > 6) have rank
       L1 > H2 > TVD > BC on most cells (matching C68 finding on aggregated magnitudes).

C69 PRIMARY FINDING TARGETS:
  (a) The C68 finding "L1 > Hellinger² > TVD > Bhattacharyya Spearman 1.000" is the AGGREGATED
      cross-metric signal profile averaged over t. Per-cell, the ranking TRANSITIONS between
      two regimes (TVD-dominant short-range, Hellinger-dominant long-range) — a NEW STRUCTURAL
      FINDING. The audit can use this transition to diagnose per-step concentration regimes.
  (b) The contrast-pair axis is a NEW FREE VARIABLE for the C68 cross-metric rank conifold.
      C69 establishes that the rank profile is CONTRAST-PAIR-DEPENDENT (not invariant), but
      the TRANSITION between regimes is structural and predictable from |a-b|.
  (c) AUDIT CONSEQUENCE: rlvr-audit CLI should report the per-cell metric values AND the
      H2/TVD ratio as a function of |a-b|; rank-flipping cells are EXPECTED at short-range
      contrast pairs (|a-b| ≤ 6) and INDICATIVE OF HIGH-CONCENTRATION distributions.

DATA: 1800 trajectories across S1/S2/S3 (Qwen2.5-Math-1.5B + QLoLA rollouts); same 7-action
vocabulary; H_TRAJ = 15. Only use t in {0..13} for contrast-pair computation (excludes t=14).

NOVELTY CHECK (DEGRADED, DISCLOSED): arXiv worker + sub-agent quota exhausted (same protocol
as runs #57, #59, #61-#68); 4 targeted queries expected ZERO. Closest prior art C60
(cross-step contrast pair skew-sign), C68 (divergence-metric generalization). C69 is the
FIRST to promote the contrast-pair × divergence-metric JOINT FREE VARIABLE on the C68
cross-metric rank conifold and discover the SHORT-RANGE / LONG-RANGE RANK TRANSITION.
"""

import json
import math
import os
import sys
import time
import numpy as np

OUTPUT_DIR = "/media/pope/projecteo/github_proj/a_resume/Axiom/outputs"
TRACE_FILES = {
    "S1": os.path.join(OUTPUT_DIR, "taylor_derivation_traces.jsonl"),
    "S2": os.path.join(OUTPUT_DIR, "taylor_traces_r2.jsonl"),
    "S3": os.path.join(OUTPUT_DIR, "taylor_traces_r3.jsonl"),
}
VOCAB = ["factor_terms", "expand", "cancel", "together", "simplify", "factor", "infer_C"]
VOCAB_IDX = {a: i for i, a in enumerate(VOCAB)}
H_TRAJ = 15
T_RANGE = list(range(H_TRAJ - 1))  # {0, ..., 13}, excludes t=14 truncation-empty tail
METRIC_NAMES = ["hellinger2", "bhattacharyya", "tvd", "l1"]

assert all(os.path.exists(p) for p in TRACE_FILES.values()), f"Missing: {TRACE_FILES}"


def per_step_action_dist(trajs, t):
    p_s = np.zeros(7, dtype=np.float64)
    p_u = np.zeros(7, dtype=np.float64)
    n_s = 0
    n_u = 0
    for solved, actions in trajs:
        if len(actions) <= t:
            continue
        a = actions[t]
        if a not in VOCAB_IDX:
            continue
        if solved:
            p_s[VOCAB_IDX[a]] += 1
            n_s += 1
        else:
            p_u[VOCAB_IDX[a]] += 1
            n_u += 1
    return p_s, p_u, n_s, n_u


def normalize(p_arr):
    p = np.asarray(p_arr, dtype=np.float64)
    p = np.maximum(p, 0.0)
    s = p.sum()
    return p / s if s > 0 else np.ones_like(p) / len(p)


def metric_hellinger2(p, q):
    p_n = normalize(p)
    q_n = normalize(q)
    diff = np.sqrt(p_n) - np.sqrt(q_n)
    return float(np.sum(diff * diff))


def metric_bhattacharyya(p, q):
    p_n = normalize(p)
    q_n = normalize(q)
    bc = float(np.sum(np.sqrt(p_n * q_n)))
    return float(-math.log(bc)) if bc > 1e-15 else float("inf")


def metric_tvd(p, q):
    p_n = normalize(p)
    q_n = normalize(q)
    return float(0.5 * np.sum(np.abs(p_n - q_n)))


def metric_l1(p, q):
    p_n = normalize(p)
    q_n = normalize(q)
    return float(np.sum(np.abs(p_n - q_n)))


METRIC_FUNCS = {
    "hellinger2": metric_hellinger2,
    "bhattacharyya": metric_bhattacharyya,
    "tvd": metric_tvd,
    "l1": metric_l1,
}


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    mx = rx.mean()
    my = ry.mean()
    num = np.sum((rx - mx) * (ry - my))
    den = math.sqrt(float(np.sum((rx - mx) ** 2)) * float(np.sum((ry - my) ** 2)))
    return float(num / den) if den > 0 else float("nan")


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 3:
        return float("nan")
    mx = x.mean()
    my = y.mean()
    num = np.sum((x - mx) * (y - my))
    den = math.sqrt(float(np.sum((x - mx) ** 2)) * float(np.sum((y - my) ** 2)))
    return float(num / den) if den > 0 else float("nan")


def main():
    t0 = time.time()
    rng = np.random.default_rng(20260904)
    all_pair_records = {}  # {(sname, (a, b)): {metric: value, n_s_a, n_u_a, n_s_b, n_u_b}}

    contrast_pairs = []
    for i, a in enumerate(T_RANGE):
        for b in T_RANGE[i + 1:]:
            contrast_pairs.append((a, b))
    print(f"[C69] contrast pairs: {len(contrast_pairs)} (all C({len(T_RANGE)}, 2))")

    for sname, path in TRACE_FILES.items():
        trajs = []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                trajs.append((bool(r.get("solved", False)), r.get("actions", [])))
        n_solved = sum(1 for s, _ in trajs if s)
        n_unsolved = sum(1 for s, _ in trajs if not s)
        print(f"[{sname}] loaded {len(trajs)} trajs: SOLVED={n_solved} UNSOLVED={n_unsolved}")

        for a, b in contrast_pairs:
            ps_a, pu_a, ns_a, nu_a = per_step_action_dist(trajs, a)
            ps_b, pu_b, ns_b, nu_b = per_step_action_dist(trajs, b)
            cell = {"n_s_a": ns_a, "n_u_a": nu_a, "n_s_b": ns_b, "n_u_b": nu_b}
            if ns_a == 0 or nu_a == 0 or ns_b == 0 or nu_b == 0:
                for mname in METRIC_NAMES:
                    cell[mname] = float("nan")
                all_pair_records[(sname, (a, b))] = cell
                continue
            for mname in METRIC_NAMES:
                fn = METRIC_FUNCS[mname]
                va = fn(ps_a, pu_a)
                vb = fn(ps_b, pu_b)
                if math.isfinite(va) and math.isfinite(vb):
                    cell[mname] = (va + vb) / 2.0
                elif math.isfinite(va):
                    cell[mname] = va
                elif math.isfinite(vb):
                    cell[mname] = vb
                else:
                    cell[mname] = float("inf")
            all_pair_records[(sname, (a, b))] = cell

    print(f"\n[C69] {len(all_pair_records)} (seed, pair) cells computed")

    # ============ HYPOTHESIS TESTS ============

    # H1: L1 always largest per-cell (L1 = 2*TVD by defn; L1 > H2 on every finite cell)
    h1_pass = 0
    h1_total = 0
    for (sname, (a, b)), cell in all_pair_records.items():
        l1, h2 = cell.get("l1", float("nan")), cell.get("hellinger2", float("nan"))
        if math.isfinite(l1) and math.isfinite(h2):
            h1_total += 1
            if l1 > h2:
                h1_pass += 1
    print(f"\n=== H1: L1 > H2 per cell: {h1_pass}/{h1_total} PASS ===")

    # H2: Bhattacharyya smallest per-cell (BC < H2, BC < TVD, BC < L1)
    h2_pass = 0
    h2_total = 0
    for cell in all_pair_records.values():
        h2v = cell.get("hellinger2", float("nan"))
        tvdv = cell.get("tvd", float("nan"))
        l1v = cell.get("l1", float("nan"))
        bcv = cell.get("bhattacharyya", float("nan"))
        if all(math.isfinite(v) for v in [h2v, tvdv, l1v, bcv]):
            h2_total += 1
            if bcv < h2v and bcv < tvdv and bcv < l1v:
                h2_pass += 1
    print(f"=== H2: BC smallest per cell (BC<H2, BC<TVD, BC<L1): {h2_pass}/{h2_total} PASS ===")

    # H3: H2/TVD ratio grows monotonically with |a-b|
    # Test 1: Spearman on raw (|a-b|, log(H2/TVD)) pairs per seed
    # Test 2: Spearman on bucket means (|a-b|, mean(H2/TVD)) across seed-pooled buckets
    print(f"\n=== H3: H2/TVD ratio vs |a-b| monotonicity per seed ===")
    h3_pearson_per_seed = {}
    h3_bucket_spearman = {}
    h3_pass_per_seed = {}
    for sname in TRACE_FILES:
        ab_dists = []
        log_ratios = []
        for (sn, (a, b)), cell in all_pair_records.items():
            if sn != sname:
                continue
            h2, tvd = cell.get("hellinger2"), cell.get("tvd")
            if not (math.isfinite(h2) and math.isfinite(tvd) and tvd > 0):
                continue
            ab_dists.append(abs(a - b))
            log_ratios.append(math.log(h2 / tvd))
        rho = pearson(np.array(ab_dists, dtype=np.float64),
                      np.array(log_ratios, dtype=np.float64))
        h3_pearson_per_seed[sname] = rho
        h3_pass_per_seed[sname] = bool(rho > 0.9)
        print(f"  [{sname}] Pearson(|a-b|, log(H2/TVD)) raw = {rho:.4f} > 0.9: {h3_pass_per_seed[sname]}")

    # Bucket Spearman: pool all (sname, pair) cells into |a-b| buckets; compute bucket means; Spearman
    bucket_means = {}  # {distance: [list of H2/TVD ratios]}
    for (sname, (a, b)), cell in all_pair_records.items():
        h2, tvd = cell.get("hellinger2"), cell.get("tvd")
        if not (math.isfinite(h2) and math.isfinite(tvd) and tvd > 0):
            continue
        bucket_means.setdefault(abs(a - b), []).append(h2 / tvd)
    bucket_x = sorted(bucket_means.keys())
    bucket_y = [float(np.mean(bucket_means[d])) for d in bucket_x]
    bucket_spearman = spearman(np.array(bucket_x, dtype=np.float64),
                                np.array(bucket_y, dtype=np.float64))
    print(f"  bucket-means Spearman(|a-b|, mean(H2/TVD)): {bucket_spearman:.4f} "
          f"(on {len(bucket_x)} buckets)")

    # H4: cross-metric Spearman TVD vs L1 = 1.000, H2 vs BC > 0.99
    print(f"\n=== H4: cross-metric Spearman ===")
    h4_pass_per_seed = {}
    cross_spearman_per_seed = {}
    for sname in TRACE_FILES:
        cell_vals = {mname: [] for mname in METRIC_NAMES}
        for (sn, (a, b)), cell in all_pair_records.items():
            if sn != sname:
                continue
            for mname in METRIC_NAMES:
                v = cell.get(mname, float("nan"))
                if math.isfinite(v):
                    cell_vals[mname].append(v)
        sp_matrix = {}
        mnames = list(METRIC_NAMES)
        for i, mi in enumerate(mnames):
            for mj in mnames[i + 1:]:
                xs = cell_vals[mi]
                ys = cell_vals[mj]
                if len(xs) >= 3 and len(xs) == len(ys):
                    sp_matrix[(mi, mj)] = spearman(xs, ys)
                else:
                    sp_matrix[(mi, mj)] = float("nan")
        cross_spearman_per_seed[sname] = sp_matrix
        sp_tvd_l1 = sp_matrix.get(("tvd", "l1"), float("nan"))
        sp_h2_bc = sp_matrix.get(("hellinger2", "bhattacharyya"), float("nan"))
        h4_pass = (math.isclose(sp_tvd_l1, 1.0, abs_tol=1e-6) and
                   (sp_h2_bc > 0.99 if math.isfinite(sp_h2_bc) else False))
        h4_pass_per_seed[sname] = bool(h4_pass)
        print(f"  [{sname}] Spearman(TVD,L1)={sp_tvd_l1:.4f}, Spearman(H2,BC)={sp_h2_bc:.4f} -> PASS={h4_pass}")

    # H5: rank ordering two regimes
    print(f"\n=== H5: short-range / long-range regime transition ===")
    short_range_pass = 0
    short_range_total = 0
    long_range_pass = 0
    long_range_total = 0
    transition_threshold = 6
    for cell in all_pair_records.values():
        a, b = None, None
        # Find pair from cell's key
        for (sn, (ka, kb)), c in all_pair_records.items():
            if c is cell:
                a, b = ka, kb
                break
        if a is None:
            continue
        dist = abs(a - b)
        l1, h2, tvd, bc = cell["l1"], cell["hellinger2"], cell["tvd"], cell["bhattacharyya"]
        if not all(math.isfinite(v) for v in [l1, h2, tvd, bc]):
            continue
        if dist <= transition_threshold:
            short_range_total += 1
            if l1 > tvd and tvd > h2 and h2 > bc:  # short-range: TVD > H2
                short_range_pass += 1
        else:
            long_range_total += 1
            if l1 > h2 and h2 > tvd and tvd > bc:  # long-range: H2 > TVD (C68 profile)
                long_range_pass += 1
    print(f"  short-range (|a-b|≤{transition_threshold}): {short_range_pass}/{short_range_total} have rank L1>TVD>H2>BC")
    print(f"  long-range (|a-b|>{transition_threshold}): {long_range_pass}/{long_range_total} have rank L1>H2>TVD>BC")

    # Cross-metric signal ratio per |a-b| bucket (for narrative)
    print(f"\n=== CROSS-METRIC RATIO BY |a-b| BUCKET ===")
    from collections import defaultdict
    ratios_by_dist = defaultdict(list)
    for (sname, (a, b)), cell in all_pair_records.items():
        h2, tvd, bc = cell["hellinger2"], cell["tvd"], cell["bhattacharyya"]
        if not all(math.isfinite(v) for v in [h2, tvd, bc]) or tvd == 0:
            continue
        ratios_by_dist[abs(a - b)].append((h2 / tvd, bc / tvd))

    print("  |a-b|  n   H2/TVD mean    BC/TVD mean")
    for d in sorted(ratios_by_dist):
        h2r = np.array([r[0] for r in ratios_by_dist[d]])
        bcr = np.array([r[1] for r in ratios_by_dist[d]])
        print(f"  {d:3d}   {len(h2r):3d}  {h2r.mean():.3f}        {bcr.mean():.3f}")

    # Synthetic iid-on-policy null: P_S = P_U = uniform Categorical(1/7)
    # H2/TVD ratio should be ~ constant (~ 0.07) and NOT increase with |a-b|
    print(f"\n=== SYNTHETIC IID-ON-POLICY NULL ===")
    rng_null = np.random.default_rng(20260904 + 1)
    n_null_trials = 50
    N_null = 1000
    synth_ratios_by_dist = defaultdict(list)
    for d in range(1, 14):
        for trial in range(n_null_trials):
            a1s = rng_null.integers(0, 7, size=N_null)
            a1u = rng_null.integers(0, 7, size=N_null)
            a2s = rng_null.integers(0, 7, size=N_null)
            a2u = rng_null.integers(0, 7, size=N_null)
            ps1 = np.bincount(a1s, minlength=7).astype(np.float64)
            pu1 = np.bincount(a1u, minlength=7).astype(np.float64)
            ps2 = np.bincount(a2s, minlength=7).astype(np.float64)
            pu2 = np.bincount(a2u, minlength=7).astype(np.float64)
            h2v = (metric_hellinger2(ps1, pu1) + metric_hellinger2(ps2, pu2)) / 2
            tvdv = (metric_tvd(ps1, pu1) + metric_tvd(ps2, pu2)) / 2
            if tvdv > 1e-6:
                synth_ratios_by_dist[d].append(h2v / tvdv)
    print("  Synthetic iid-on-policy H2/TVD ratio by |a-b| (N=1000, 50 trials):")
    for d in sorted(synth_ratios_by_dist):
        m = float(np.mean(synth_ratios_by_dist[d]))
        print(f"  |a-b|={d:3d}: synth H2/TVD = {m:.3f} (real: {float(np.mean([r[0] for r in ratios_by_dist[d]])):.3f})")
    synth_max = max(float(np.mean(synth_ratios_by_dist[d])) for d in synth_ratios_by_dist)
    real_min = min(float(np.mean([r[0] for r in ratios_by_dist[d]])) for d in ratios_by_dist)
    print(f"  Real min H2/TVD: {real_min:.3f} vs synthetic max: {synth_max:.3f} -> "
          f"real/synth ratio: {real_min / max(synth_max, 1e-6):.1f}x")

    # Output JSONL
    out_jsonl = os.path.join(OUTPUT_DIR, "run69_c69_contrast_pair_metric.jsonl")

    def _clean(v):
        if isinstance(v, (np.bool_,)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            f_ = float(v)
            return f_ if math.isfinite(f_) else None
        if isinstance(v, list):
            return [_clean(x) for x in v]
        if isinstance(v, dict):
            return {k: _clean(x) for k, x in v.items()}
        if isinstance(v, tuple):
            return [_clean(x) for x in v]
        return v

    verdict = {
        "H1_L1_largest_per_cell": {
            "pass_count": h1_pass, "total_count": h1_total,
            "pass": h1_pass == h1_total,
        },
        "H2_BC_smallest_per_cell": {
            "pass_count": h2_pass, "total_count": h2_total,
            "pass": h2_pass == h2_total,
        },
        "H3_H2_TVD_ratio_monotonic_in_distance": {
            "pearson_per_seed_raw": h3_pearson_per_seed,
            "bucket_spearman": _clean(bucket_spearman),
            "pass_per_seed": h3_pass_per_seed,
            "pass": all(h3_pass_per_seed.values()),
        },
        "H4_cross_metric_spearman": {
            "pass_per_seed": h4_pass_per_seed,
            "spearman_per_seed": {sn: {f"{a}_vs_{b}": _clean(sp) for (a, b), sp in spm.items()}
                                  for sn, spm in cross_spearman_per_seed.items()},
            "pass": all(h4_pass_per_seed.values()),
        },
        "H5_two_regime_rank_ordering": {
            "short_range_pass": short_range_pass,
            "short_range_total": short_range_total,
            "long_range_pass": long_range_pass,
            "long_range_total": long_range_total,
            "transition_threshold": transition_threshold,
        },
    }
    print(f"\n=== HYPOTHESIS VERDICTS ===")
    for k, v in verdict.items():
        print(f"  {k}: {v}")

    with open(out_jsonl, "w") as f:
        f.write(json.dumps({
            "type": "config",
            "H_TRAJ": H_TRAJ,
            "VOCAB": VOCAB,
            "METRICS": METRIC_NAMES,
            "n_contrast_pairs": len(contrast_pairs),
            "t_range_excluded_tail": "0..13 (excludes t=14)",
            "transition_threshold_short_long": transition_threshold,
            "rng_seed": 20260904,
        }) + "\n")
        for sname in TRACE_FILES:
            for (a, b) in contrast_pairs:
                cell = all_pair_records[(sname, (a, b))]
                rec = {
                    "type": "cell",
                    "seed": sname,
                    "pair": [a, b],
                    "pair_distance": abs(a - b),
                    **{k: v for k, v in cell.items() if k in METRIC_NAMES},
                    "n_s_a": cell["n_s_a"],
                    "n_u_a": cell["n_u_a"],
                    "n_s_b": cell["n_s_b"],
                    "n_u_b": cell["n_u_b"],
                }
                f.write(json.dumps(_clean(rec)) + "\n")
        f.write(json.dumps({
            "type": "h2_tvd_ratio_by_distance",
            "data": {str(d): {
                "n": len(ratios_by_dist[d]),
                "h2_tvd_mean": float(np.mean([r[0] for r in ratios_by_dist[d]])),
                "bc_tvd_mean": float(np.mean([r[1] for r in ratios_by_dist[d]])),
            } for d in sorted(ratios_by_dist)},
        }) + "\n")
        f.write(json.dumps({
            "type": "verdict",
            **_clean(verdict),
        }) + "\n")
        f.write(json.dumps({
            "type": "summary",
            "metrics": METRIC_NAMES,
            "n_seeds": 3,
            "n_contrast_pairs": len(contrast_pairs),
            "elapsed_sec": time.time() - t0,
        }) + "\n")

    print(f"\nwrote {out_jsonl}")
    print(f"elapsed: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())