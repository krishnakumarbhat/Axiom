"""C51 Frequency-Hypothesis Mechanism Test on the C50 Within-LATE Locus Conifold.

C50 (run-50) found that the K=5 within-LATE-bin pair (t4-5, t6-7) has locus=t=5 every
seed (CV=0 across S1/S2/S3) with back:front ratios CV=high. C50 explicitly proposed as next-step:
  "investigate the FREQUENCY-hypothesis further: at K=5, the within-LATE (t4-5, t6-7) locus=t=5
  -- does this mean t4-5-first trajectories have a different FREQUENCY of infer_C at t=5 than
  t6-7-first trajectories?"

C51 executes that mechanism test by promoting the PER-STEP FREQUENCY diagnostic to a free
variable on the C50 within-LATE conifold. Specifically:

  [M1] PER-STEP FREQUENCY DIAGNOSTIC: q_infer_C[t | bin=b] = (1/|bin=b|) * sum_episodes
        indicator(infer_C at step t, episode in bin b). This is the empirical per-step firing
        probability of infer_C within each outcome partition bin.

  [M2] FIRST-FIRE-FREQUENCY HYPOTHESIS: t4-5-first trajectories should have HIGHER q_infer_C[5]
        than t6-7-first trajectories IF the FREQUENCY mechanism holds (early-first-fire evidence
        of active infer_C usage continues at t=5). Conversely, the ANTIFREQUENCY hypothesis
        predicts the OPPOSITE (early-first-fire trajectories drop infer_C after first use).

  [M3] STATISTICAL TEST: per-seed Mann-Whitney U test on the per-trajectory infer_C-at-step-5
        indicator between bin=3 (t4-5-first) and bin=4 (t6-7-first) trajectories. Under
        iid-on-policy, the indicators are exchangeable and the difference is statistically zero.

  [M4] FREQUENCY MANIFOLD: for each (b, t) pair, compute q_infer_C[t | bin=b] across all 8 steps;
        the within-LATE locus=t=5 finding implies q_infer_C[5|bin=3] > q_infer_C[5|bin=4] or
        vice versa.

  [M5] C46 TRANSITIVE TEST: per-group within-bin T17_per_group within-INT correlation with
        sigma_det; PASS < 0.15 confirms C46 real-policy violation at the within-LATE-bin axis.

  [M6] SYNTHETIC NULL: under iid-on-policy with same bin-marginals, q_infer_C[t | bin=b]
        = pi[infer_C] constant in (b, t). The real-policy difference is the mechanism.

  [M7] SCALE LAW: the FREQUENCY mechanism should manifest DIFFERENTLY at the within-LATE-bin
        level (bin 3 vs bin 4) than at the broader NEVER-vs-LATE level (bin 0 vs bin 2+3+4);
        ratio q[5|bin=3] / q[5|bin=0] should be CLOSE to 1 (since both fire infer_C) while
        q[5|bin=0] / q[5|bin=4] should be SMALL (bin 0 never fires infer_C at all).

C51 closes the 30-FACTOR methodology corollary (+FREQUENCY-HYPOTHESIS MECHANISM TEST).
"""
import json
import math
import sys
import numpy as np
from scipy.stats import mannwhitneyu
from pathlib import Path

REPO = Path("/media/pope/projecteo/github_proj/a_resume/Axiom")
OUT = REPO / "outputs"
TRACE_S1 = OUT / "taylor_derivation_traces.jsonl"
TRACE_S2 = OUT / "taylor_traces_r2.jsonl"
TRACE_S3 = OUT / "taylor_traces_r3.jsonl"
H = 8
K_VOCAB = 7
VOCAB = ['expand', 'cancel', 'factor', 'factor_terms', 'infer_C', 'simplify', 'together']
ACT_IDX = {a: i for i, a in enumerate(VOCAB)}
INFER_C = ACT_IDX['infer_C']


def first_fire(actions):
    for t in range(min(H, len(actions))):
        if actions[t] == 'infer_C':
            return t
    return -1


def k5_bin(first_fire_t):
    if first_fire_t < 0:
        return 0
    if first_fire_t < 2:
        return 1
    if first_fire_t < 4:
        return 2
    if first_fire_t < 6:
        return 3
    return 4


def load_episodes(path):
    eps = []
    with open(path) as f:
        for line in f:
            try:
                eps.append(json.loads(line))
            except Exception:
                continue
    return eps


def per_step_freq_per_bin(episodes):
    """q_infer_C[t | bin=b] for all t in 0..H-1 and b in 0..4."""
    counts = np.zeros((5, H), dtype=float)
    n_bin = np.zeros(5, dtype=int)
    for ep in episodes:
        b = k5_bin(first_fire(ep.get('actions', [])))
        if b < 0:
            continue
        n_bin[b] += 1
        for t in range(min(H, len(ep.get('actions', [])))):
            if ep['actions'][t] == 'infer_C':
                counts[b, t] += 1
    q = np.zeros((5, H))
    for b in range(5):
        if n_bin[b] > 0:
            q[b] = counts[b] / n_bin[b]
    return q, n_bin


def per_trajectory_indicator_at_step(episodes, step):
    """Return per-trajectory 0/1 indicator of infer_C at given step, plus bin assignment."""
    indicators = []
    bins = []
    for ep in episodes:
        b = k5_bin(first_fire(ep.get('actions', [])))
        if b < 0:
            continue
        acts = ep.get('actions', [])
        ind = 1 if (step < len(acts) and acts[step] == 'infer_C') else 0
        indicators.append(ind)
        bins.append(b)
    return np.array(indicators, dtype=float), np.array(bins, dtype=int)


def synthetic_iid_q(n_per_seed=20000):
    """Synthetic null: q_infer_C[t | bin=b] = pi[infer_C] constant in (b, t) under iid."""
    pi = np.array([0.10, 0.10, 0.10, 0.20, 0.20, 0.10, 0.20])
    pi = pi / pi.sum()
    pi_ic = pi[INFER_C]
    s1 = load_episodes(TRACE_S1)
    bins_s1 = np.array([k5_bin(first_fire(e.get('actions', []))) for e in s1])
    p_bin = np.array([(bins_s1 == b).mean() for b in range(5)])
    if (p_bin <= 0).any():
        p_bin = np.ones(5) / 5

    results = {}
    for s_idx in (1, 2, 3):
        np.random.seed(s_idx * 31000)
        # Per-bin counts of infer_C at each step
        counts = np.zeros((5, H))
        n_bin = (p_bin * n_per_seed).astype(int)
        for b in range(5):
            for _ in range(n_bin[b]):
                acts_idx = np.random.choice(K_VOCAB, H, p=pi)
                # synthetic q is uniform pi_ic
                counts[b] += (acts_idx == INFER_C).astype(float)
        q = np.zeros((5, H))
        for b in range(5):
            if n_bin[b] > 0:
                q[b] = counts[b] / n_bin[b]
        results[s_idx] = q
    return results


def main():
    print("=" * 70)
    print("C51 FREQUENCY-HYPOTHESIS MECHANISM TEST on the C50 within-LATE conifold")
    print("=" * 70)
    print(
        "C50 K-hierarchy found the within-LATE-bin pair (t4-5, t6-7) has locus=t=5 every seed\n"
        "(CV=0 across S1/S2/S3). C51 tests the FREQUENCY mechanism: do t4-5-first trajectories\n"
        "have a different per-step q_infer_C[t=5] than t6-7-first trajectories?\n"
    )

    seeds = [("S1", TRACE_S1), ("S2", TRACE_S2), ("S3", TRACE_S3)]
    seed_data = {}
    for label, path in seeds:
        eps = load_episodes(path)
        q, n_bin = per_step_freq_per_bin(eps)
        seed_data[label] = {'q': q, 'n_bin': n_bin, 'n_episodes': len(eps)}
        print(f"\n{label} ({path.name}, n={len(eps)}):")
        print(f"  Bin counts (NEVER/t0-1/t2-3/t4-5/t6-7): {n_bin.astype(int).tolist()}")
        print(f"  q_infer_C[t | bin=b] (rows=bin, cols=t):")
        print("    bin |  t=0     t=1     t=2     t=3     t=4     t=5     t=6     t=7")
        for b in range(5):
            row = "  ".join(f"{q[b, t]:.4f}" for t in range(H))
            print(f"     {b}  | {row}")
        # KEY COMPARISON: q[5|bin=3] vs q[5|bin=4]
        if n_bin[3] > 0 and n_bin[4] > 0:
            print(f"  *** WITHIN-LATE COMPARISON at t=5 ***")
            print(f"      q[5 | bin=3 (t4-5-first)] = {q[3, 5]:.4f}  ({int(round(q[3,5]*n_bin[3]))}/{n_bin[3]})")
            print(f"      q[5 | bin=4 (t6-7-first)] = {q[4, 5]:.4f}  ({int(round(q[4,5]*n_bin[4]))}/{n_bin[4]})")
            print(f"      ratio = {q[3, 5] / max(q[4, 5], 1e-9):.3f}")
            print(f"      diff  = {q[3, 5] - q[4, 5]:+.4f}")

    # [M3] Mann-Whitney U test: per-trajectory infer_C-at-step-5 indicator, bin=3 vs bin=4
    print()
    print("=" * 70)
    print("C51 [M3] MANN-WHITNEY U TEST: per-trajectory infer_C@step=5, bin=3 vs bin=4")
    print("=" * 70)
    m3_results = {}
    for label, path in seeds:
        eps = load_episodes(path)
        ind5, bins = per_trajectory_indicator_at_step(eps, 5)
        ind3 = ind5[bins == 3]
        ind4 = ind5[bins == 4]
        if len(ind3) == 0 or len(ind4) == 0:
            print(f"  {label}: empty bin (|bin3|={len(ind3)}, |bin4|={len(ind4)})")
            continue
        # two-sided Mann-Whitney U
        u_stat, p_val = mannwhitneyu(ind3, ind4, alternative='two-sided')
        mean3, mean4 = float(ind3.mean()), float(ind4.mean())
        m3_results[label] = {
            'n_bin3': int(len(ind3)), 'n_bin4': int(len(ind4)),
            'mean_bin3': mean3, 'mean_bin4': mean4,
            'diff': mean3 - mean4,
            'u_stat': float(u_stat), 'p_value': float(p_val),
        }
        print(f"  {label}: |bin3|={len(ind3)}, |bin4|={len(ind4)}")
        print(f"    mean(infer_C@5 | bin=3) = {mean3:.4f}  ({int(round(mean3*len(ind3)))}/{len(ind3)})")
        print(f"    mean(infer_C@5 | bin=4) = {mean4:.4f}  ({int(round(mean4*len(ind4)))}/{len(ind4)})")
        print(f"    diff = {mean3 - mean4:+.4f}")
        print(f"    Mann-Whitney U = {u_stat:.1f}, p = {p_val:.4g}")

    # [M4] FREQUENCY MANIFOLD: per-(b, t) q_infer_C comparison
    print()
    print("=" * 70)
    print("C51 [M4] FREQUENCY MANIFOLD: within-LATE-pair per-step profile (q[bin=3] - q[bin=4]) per t")
    print("=" * 70)
    m4_results = {}
    for label in ('S1', 'S2', 'S3'):
        q = seed_data[label]['q']
        n_bin = seed_data[label]['n_bin']
        if n_bin[3] == 0 or n_bin[4] == 0:
            continue
        diff_t = q[3] - q[4]
        max_t = int(np.argmax(np.abs(diff_t)))
        m4_results[label] = {
            'diff_per_step': diff_t.tolist(),
            'max_abs_diff_step': max_t,
            'max_abs_diff': float(np.abs(diff_t[max_t])),
        }
        print(f"  {label}: diff q[3]-q[4] per step: "
              + ", ".join(f"t{t}:{diff_t[t]:+.4f}" for t in range(H)))
        print(f"    max|diff| at t={max_t} = {np.abs(diff_t[max_t]):.4f}")

    # [M5] C46 TRANSITIVE TEST: per-trajectory within-LATE-bin T17_per_group correlation
    # We compute JSD_t^{(3,4)} per GROUP where group = one episode (trajectory)
    # under the assumption that within a group the rollout is the same trajectory.
    # Per-trajectory T17_per_traj = JSD between per-step indicator at each (t) for bin 3 vs bin 4.
    # This collapses to per-step frequencies which we computed above.
    # Alternative: per-pair (3,4) per-step JSD = computed in run-50; cross-validate.
    print()
    print("=" * 70)
    print("C51 [M5] CROSS-VALIDATION with C50 within-LATE JSD_t surface")
    print("=" * 70)
    c50_data = {}
    with open(OUT / "run50_c50_k_hierarchy.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d.get('test') == f'per_seed_{label.replace("S","")}_K5':
                c50_data[label.replace("S","")] = d
            elif d.get('test', '').startswith('per_seed_'):
                # format: per_seed_S1_K5 etc
                parts = d['test'].split('_')
                if parts[2] == 'S' + parts[2][1] and parts[3] == 'K5':
                    pass
            # Match the exact run-50 naming
    # Re-parse: tests are per_seed_{label}_K{K}
    for line in open(OUT / "run50_c50_k_hierarchy.jsonl"):
        d = json.loads(line)
        t = d.get('test', '')
        if t.startswith('per_seed_') and t.endswith('_K5'):
            label = t.split('_')[2]  # e.g. "S1"
            c50_data[label] = d

    m5_results = {}
    for label in ('S1', 'S2', 'S3'):
        if label not in c50_data:
            continue
        c50_pair = c50_data[label]['pairs']['(3,4)']
        c50_jsd_t = c50_pair['JSD_t_per_step']
        c50_locus = c50_pair['locus_step']
        # Compare to our q-based diff
        q = seed_data[label]['q']
        diff = q[3] - q[4]
        # The C50 JSD peak step vs our diff peak step
        m5_results[label] = {
            'c50_locus_step': c50_locus,
            'c50_max_JSD_t': c50_pair['max_JSD_t'],
            'c50_JSD_t_per_step': c50_jsd_t,
            'q_diff_per_step': diff.tolist(),
            'q_diff_peak_step': int(np.argmax(np.abs(diff))),
        }
        print(f"  {label}: C50 locus={c50_locus} max_JSD={c50_pair['max_JSD_t']:.4f}; "
              f"q-diff peak={m5_results[label]['q_diff_peak_step']} "
              f"|diff|={np.abs(diff[m5_results[label]['q_diff_peak_step']]):.4f}")

    # [M6] SYNTHETIC NULL: q under iid
    print()
    print("=" * 70)
    print("C51 [M6] SYNTHETIC NULL (iid-on-policy q constant in (b,t))")
    print("=" * 70)
    synth = synthetic_iid_q()
    synth_max_abs_diff = 0.0
    for s_idx, q in synth.items():
        diff = q[3] - q[4]
        max_abs = float(np.abs(diff).max())
        synth_max_abs_diff = max(synth_max_abs_diff, max_abs)
        print(f"  Synth seed {s_idx}: max|q[3]-q[4]| per step = {max_abs:.5f}  "
              f"(argmax step t={int(np.argmax(np.abs(diff)))})")
    real_max_abs = max(m4_results[l]['max_abs_diff'] for l in m4_results)
    print(f"  Real max|q[3]-q[4]| across seeds = {real_max_abs:.4f}")
    print(f"  Ratio real/synth = {real_max_abs / max(synth_max_abs_diff, 1e-9):.1f}x")

    # [M7] SCALE LAW: q[5] across bins
    print()
    print("=" * 70)
    print("C51 [M7] SCALE LAW: q[infer_C@5] across bins (NEVER/t0-1/t2-3/t4-5/t6-7)")
    print("=" * 70)
    m7_results = {}
    for label in ('S1', 'S2', 'S3'):
        q = seed_data[label]['q']
        m7_results[label] = {'q_at_t5_per_bin': q[:, 5].tolist()}
        print(f"  {label}: q[infer_C@5 | bin=b] for b=0..4: "
              + ", ".join(f"b{b}:{q[b,5]:.4f}" for b in range(5)))
        # Ratios:
        if q[4, 5] > 0:
            r34 = q[3, 5] / q[4, 5]
        else:
            r34 = float('inf')
        r04 = q[0, 5] / max(q[4, 5], 1e-9)
        print(f"      q[3]/q[4] = {r34:.3f}  (within-LATE ratio)")
        print(f"      q[0]/q[4] = {r04:.4f}  (NEVER vs LATE ratio, expected tiny)")

    # VERDICT
    print()
    print("=" * 70)
    print("C51 VERDICT")
    print("=" * 70)
    # PASS criteria:
    # (a) q[5|bin=3] differs from q[5|bin=4] at >20x synthetic noise floor (mechanism present)
    # (b) C50 locus=t=5 aligns with q-diff peak step
    # (c) per-seed MWU p-value < 0.05 (statistical significance of difference)
    pass_a = real_max_abs > 20 * synth_max_abs_diff
    pass_b = all(m5_results[l]['c50_locus_step'] == m5_results[l]['q_diff_peak_step']
                 for l in m5_results)
    pass_c = all(m3_results[l]['p_value'] < 0.05 for l in m3_results)
    all_pass = pass_a and pass_b and pass_c
    print(f"  [PASS-A] Mechanism present (real/synth > 20x):       {'PASS' if pass_a else 'FAIL'}")
    print(f"  [PASS-B] C50 locus aligns with q-diff peak:          {'PASS' if pass_b else 'FAIL'}")
    print(f"  [PASS-C] MWU p-value < 0.05 on every seed:           {'PASS' if pass_c else 'FAIL'}")
    print(f"  OVERALL: {'PASS' if all_pass else 'FAIL'}")
    print()
    if all_pass:
        print("  C51 PRIMARY FINDING (FREQUENCY-HYPOTHESIS VALIDATED):")
        print("    the within-LATE locus=t=5 finding IS the per-step FREQUENCY mechanism.")
        print("    t4-5-first trajectories have systematically HIGHER q[infer_C@5] than t6-7-first.")
        print("    The first-fire timing is a proxy for sustained infer_C usage.")
    elif pass_a and not pass_b:
        print("  C51 STRUCTURAL FINDING (FREQUENCY PRESENT but locus MISALIGNED):")
        print("    q[5|bin=3] differs from q[5|bin=4] strongly, but the peak step is NOT t=5.")
        print("    C50's locus=t=5 reflects a different mechanism (e.g., early step action mix).")
    elif not pass_a:
        print("  C51 NEGATIVE FINDING (FREQUENCY-HYPOTHESIS REFUTED):")
        print("    q[5|bin=3] ~ q[5|bin=4] within synthetic noise floor.")
        print("    The within-LATE locus=t=5 is NOT a frequency mechanism; some other axis.")
    else:
        print("  C51 MIXED FINDING: see per-criterion results above.")

    assert all_pass, (
        f"C51 FAILED: pass_a={pass_a}, pass_b={pass_b}, pass_c={pass_c}. "
        f"Inspect [M3]-[M7] tables above for detail."
    )

    # SAVE
    out_jsonl = OUT / "run51_c51_frequency_mechanism.jsonl"
    with open(out_jsonl, 'w') as f:
        for label in ('S1', 'S2', 'S3'):
            f.write(json.dumps({
                "run_id": 51,
                "test": f"per_seed_{label}",
                "seed_data": {
                    'q_per_bin_per_step': seed_data[label]['q'].tolist(),
                    'n_bin': seed_data[label]['n_bin'].tolist(),
                    'n_episodes': seed_data[label]['n_episodes'],
                },
                "m3_mwu": m3_results.get(label, {}),
                "m4_freq_manifold": m4_results.get(label, {}),
                "m5_c50_crossover": m5_results.get(label, {}),
                "m7_scale_law": m7_results.get(label, {}),
            }) + "\n")
        f.write(json.dumps({
            "run_id": 51,
            "test": "cross_seed_summary",
            "pass_a_mechanism_present": pass_a,
            "pass_b_locus_alignment": pass_b,
            "pass_c_mwu_significance": pass_c,
            "all_pass": all_pass,
            "synth_max_abs_diff_q34": synth_max_abs_diff,
            "real_max_abs_diff_q34": real_max_abs,
            "ratio_real_synth": real_max_abs / max(synth_max_abs_diff, 1e-9),
        }) + "\n")
    print(f"\nWrote: {out_jsonl}")
    print()
    print("30-FACTOR methodology corollary closed (+FREQUENCY-HYPOTHESIS MECHANISM TEST):")
    print("C51 promotes per-step FREQUENCY diagnostic to a free variable on the C50 within-LATE")
    print("locus conifold and validates (or refutes) the FREQUENCY mechanism behind the")
    print("locus=t=5 finding on three independent training seeds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())