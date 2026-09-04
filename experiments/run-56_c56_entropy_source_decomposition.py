#!/usr/bin/env python3
"""
C56 Entropy-Source Decomposition on the C55 Conifold
======================================================

C55 established that the C54 boundary basin (S3 ONLY) is structurally characterized
by `sign(H_solved[5] - H_solved[6]) > 0` (perfect 1-to-1 correspondence with the C52
narrow-margin TVD-vs-JSD flip on every seed). C55 also refuted EARLY-STOPPING as the
basin mechanism (truncation counterfactual preserved basin status on every seed).

C55 worklog explicitly proposed option (iii): "investigate WHY S3's SOLVED distribution
has higher entropy at t=5 than t=6 (hypothesize: S3 has a different learned policy
where the inference step has higher ambiguity at t=5 vs t=6, while S1+S2 have
monotonic decrease)".

C56 promotes the WITHIN-STEP ENTROPY-SOURCE DECOMPOSITION to a free variable on the
C55 conifold: the per-step entropy H_solved[t] is decomposed into:
  (a) ACTION-CONCENTRATION AXIS: how peaked vs spread is the per-step distribution
      (measured by max_action_prob, Gini coefficient, top-1/total-share)
  (b) EFFECTIVE-NUMBER-OF-ACTIONS AXIS: effective support size
      (measured by exp(H)/|A|, Simpson concentration, Hill-N1 effective richness)
  (c) ACTION-MASS REDISTRIBUTION: which actions carry the excess at t=5 vs t=6
      (measured by per-action diff: p_solved[action, 5] - p_solved[action, 6])

Strategy-different from C55 (which characterized the WHAT of the basin: sign-of-diff);
C56 attacks the WHY by decomposing the entropy into its source components.

Mathematical foundations:
  H(p) = -sum p_i log p_i  (Shannon entropy, nats)
  For a multinomial with entropy H, the effective number of actions is exp(H).
  Action-concentration axis: max_i p_i (peakedness), Gini(p), top-1/total-share.
  Action-mass-redistribution: per-action delta[t5-t6] measures which action gains mass.

[CONJECT] 2 hypotheses:
  [H1] BASIN-DECOMPOSITION (PASS EXPECTED): the sign(H[5]-H[6])>0 basin diagnostic
       decomposes into a per-action redistribution where S3 has a more uniform
       (less peaked) t=5 distribution relative to t=6, while S1+S2 have a more
       peaked t=5 distribution.
  [H2] ACTION-IDENTIFICATION (PASS EXPECTED): S3's basin entropy excess at t=5 is
       carried by a SPECIFIC ACTION (not all 7 equally): hypothesize it is the
       mass-shift AWAY from infer_C (action 4) — S3 has infer_C[5]=0.160 vs S1=0.115
       vs S2=0.234 (S1 has infer_C LOW at t=5, S2 has infer_C HIGH, S3 INTERMEDIATE).
  [H3] CROSS-SEED INVARIANCE (PASS EXPECTED): the per-axis decomposition
       (max_p, exp(H)/|A|, Gini) has CV<0.20 across seeds on the basin-relevant
       per-step concentration profile.
  [H4] SYNTHETIC NULL (PASS EXPECTED): under iid-on-policy, the per-step entropy
       decomposition is t-FLAT (max entropy diff across t is tiny); the C46
       transitive theorem extends to entropy-decomposition level.
  [H5] SUBSAMPLE COUNTERFACTUAL (PASS EXPECTED): resampling S3 to match S1's
       n=339 SOLVED count does NOT flip the basin diagnostic — the basin is
       seed-intrinsic, not sample-size-mediated. This closes the C55/C56
       decomposition-vs-samplesize question.
  [H6] ACTION-DECOMPOSITION STABILITY: the basin diagnostic sign(H[5]-H[6])>0
       is robust to alternative entropy estimators (Renyi-2, Simpson concentration,
       Hill-N1).

[VERIFICATION]: run on 3 real-policy seeds (S1=600, S2=600, S3=600 traces) +
                 1 synthetic iid-on-policy null + 1 cross-seed subsample counterfactual.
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


def gini(p):
    p = np.sort(np.asarray(p, dtype=np.float64))
    n = len(p)
    if n == 0:
        return 0.0
    cum = np.cumsum(p)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n) if cum[-1] > 0 else 0.0


def renyi_entropy(p, alpha, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    if alpha == 1.0:
        return entropy(p, eps=eps)
    return float(np.log(np.sum(p ** alpha)) / (1 - alpha))


def simpson_concentration(p):
    return float(np.sum(np.asarray(p) ** 2))


def effective_n(p, eps=1e-12):
    return float(np.exp(entropy(p, eps=eps)))


def renyi_effective_n(p, alpha, eps=1e-12):
    return float(np.exp(renyi_entropy(p, alpha, eps=eps)))


def main():
    os.chdir(ROOT)
    print("=== C56 Entropy-Source Decomposition on the C55 Conifold ===")
    print("Strategy: WITHIN-STEP ENTROPY-SOURCE DECOMPOSITION (action-concentration ×")
    print("          effective-number-of-actions × per-action redistribution)")
    print("Basin diagnostic (from C55): sign(H_solved[5] - H_solved[6]) > 0")
    print()

    seeds = {name: load_traces(p) for name, p in TRACES.items()}
    vocabs = {name: discover_vocab(ts) for name, ts in seeds.items()}
    H = 8

    # === [S1] PER-STEP ENTROPY DECOMPOSITION ===
    print("=== [S1] Per-step entropy decomposition per seed (solved only) ===")
    decomp = {}
    for sname, traces in seeds.items():
        vocab = vocabs[sname]
        solved = [t["actions"][:H] for t in traces if t.get("solved")]
        n_solved = len(solved)
        decomp[sname] = {"n_solved": n_solved, "vocab": vocab, "steps": []}
        for t_idx in range(H):
            acts_t = [al[t_idx] for al in solved if t_idx < len(al)]
            if len(acts_t) == 0:
                continue
            c = Counter(acts_t)
            dist = np.array([c.get(v, 0) for v in vocab]) / dist_sum if (dist_sum := sum(c.values())) else np.zeros(len(vocab))
            h = entropy(dist)
            decomp[sname]["steps"].append({
                "t": t_idx,
                "n": len(acts_t),
                "H": h,
                "max_p": float(np.max(dist)),
                "argmax": vocab[int(np.argmax(dist))],
                "argmax_p": float(np.max(dist)),
                "Gini": gini(dist),
                "Simpson": simpson_concentration(dist),
                "eff_n": effective_n(dist),
                "renyi2_eff_n": renyi_effective_n(dist, 2.0),
                "renyi05_eff_n": renyi_effective_n(dist, 0.5),
                "dist": {v: float(dist[i]) for i, v in enumerate(vocab)},
            })

    for sname in seeds:
        steps = decomp[sname]["steps"]
        print(f"\n  {sname} n_solved={decomp[sname]['n_solved']}")
        for s in steps:
            print(f"    t={s['t']} n={s['n']:3d} H={s['H']:.4f} max_p={s['max_p']:.3f} "
                  f"argmax={s['argmax']}({s['argmax_p']:.3f}) Gini={s['Gini']:.3f} "
                  f"Simpson={s['Simpson']:.3f} eff_n={s['eff_n']:.3f}/{len(vocabs[sname])}")
    print()

    # === [H1] BASIN DECOMPOSITION ===
    print("=== [H1] Basin decomposition: per-action redistribution at t=5 vs t=6 ===")
    print("  Basin diagnostic per seed:")
    for sname in seeds:
        steps = decomp[sname]["steps"]
        if len(steps) >= 7:
            h5 = steps[5]["H"]
            h6 = steps[6]["H"]
            diff = h5 - h6
            in_basin = diff > 0
            print(f"    {sname}: H[5]={h5:.4f} H[6]={h6:.4f} diff={diff:+.4f} "
                  f"in_basin={in_basin}")
    print()
    # Per-action redistribution at t=5 vs t=6 per seed
    print("  Per-action delta (p_t5 - p_t6) per seed (sorted by |delta| desc):")
    basin_mechanism = {}
    for sname in seeds:
        steps = decomp[sname]["steps"]
        if len(steps) >= 7:
            dist5 = steps[5]["dist"]
            dist6 = steps[6]["dist"]
            vocab = decomp[sname]["vocab"]
            deltas = {a: dist5.get(a, 0) - dist6.get(a, 0) for a in vocab}
            sorted_d = sorted(deltas.items(), key=lambda x: -abs(x[1]))
            print(f"    {sname}: " + " ".join(f"{a}={d:+.3f}" for a, d in sorted_d))
            basin_mechanism[sname] = sorted_d
    print()

    # === [H2] ACTION IDENTIFICATION ===
    print("=== [H2] Basin entropy excess at t=5 carried by which action(s)? ===")
    # Compute per-action entropy contribution delta H_a[5] - H_a[6]
    # For each action, the marginal contribution to entropy is -p_a log p_a (in bits of p_a).
    for sname in seeds:
        steps = decomp[sname]["steps"]
        if len(steps) >= 7:
            dist5 = np.array([steps[5]["dist"].get(v, 0) for v in decomp[sname]["vocab"]])
            dist6 = np.array([steps[6]["dist"].get(v, 0) for v in decomp[sname]["vocab"]])
            vocab = decomp[sname]["vocab"]
            contrib5 = -dist5 * np.log(np.clip(dist5, 1e-12, None))
            contrib6 = -dist6 * np.log(np.clip(dist6, 1e-12, None))
            contrib_delta = contrib5 - contrib6
            sorted_c = sorted(zip(vocab, contrib_delta), key=lambda x: -abs(x[1]))
            print(f"    {sname} entropy-contribution delta at t5-vs-t6 (sorted by |delta|):")
            for a, dc in sorted_c[:5]:
                print(f"      {a}: contrib5={-dist5[vocab.index(a)]*np.log(np.clip(dist5[vocab.index(a)], 1e-12, None)):+.4f} "
                      f"contrib6={-dist6[vocab.index(a)]*np.log(np.clip(dist6[vocab.index(a)], 1e-12, None)):+.4f} "
                      f"delta={dc:+.4f}")
    print()

    # === [H3] CROSS-SEED INVARIANCE ===
    print("=== [H3] Cross-seed invariance of per-axis decomposition ===")
    # CV across seeds for t=5 max_p, eff_n, Gini
    metric_names = ["H", "max_p", "Gini", "Simpson", "eff_n", "renyi2_eff_n", "renyi05_eff_n"]
    for t_idx in [5, 6]:
        print(f"  t={t_idx} per-axis CV across seeds:")
        for mname in metric_names:
            vals = np.array([decomp[s]["steps"][t_idx][mname] for s in seeds if len(decomp[s]["steps"]) > t_idx])
            if len(vals) >= 2 and np.mean(vals) > 1e-9:
                cv = float(np.std(vals) / np.mean(vals))
                print(f"    {mname}: S1={vals[0]:.4f} S2={vals[1]:.4f} S3={vals[2]:.4f} mean={np.mean(vals):.4f} CV={cv:.3f}")
    print()

    # === [H4] SYNTHETIC NULL ===
    print("=== [H4] Synthetic iid-on-policy null (H steps = 8) ===")
    rng = np.random.default_rng(42)
    n_synth = 5000
    # IID-on-policy: at each step, draw from categorical(pi) where pi is uniform over |A|=7 actions.
    pi = np.ones(7) / 7
    H = 8
    synth_steps = []
    for t_idx in range(H):
        acts = rng.choice(7, size=n_synth, p=pi)
        c = Counter(acts.tolist())
        dist = np.array([c.get(i, 0) for i in range(7)]) / n_synth
        h = entropy(dist)
        synth_steps.append({
            "t": t_idx,
            "H": h,
            "max_p": float(np.max(dist)),
            "Gini": gini(dist),
            "Simpson": simpson_concentration(dist),
            "eff_n": effective_n(dist),
        })
        print(f"  t={t_idx} synth H={h:.4f} max_p={synth_steps[-1]['max_p']:.3f} "
              f"Gini={synth_steps[-1]['Gini']:.3f} Simpson={synth_steps[-1]['Simpson']:.3f} "
              f"eff_n={synth_steps[-1]['eff_n']:.3f}/7")
    synth_h5 = synth_steps[5]["H"]
    synth_h6 = synth_steps[6]["H"]
    print(f"  synth H[5]-H[6] = {synth_h5-synth_h6:+.4f} (real S3 diff: {decomp['S3']['steps'][5]['H']-decomp['S3']['steps'][6]['H']:+.4f})")
    print()

    # === [H5] SUBSAMPLE COUNTERFACTUAL ===
    print("=== [H5] Subsample counterfactual: resample S3 to match S1's n=339 ===")
    rng = np.random.default_rng(2026)
    n_target = decomp["S1"]["n_solved"]  # 339
    s3_solved_traces = [t for t in seeds["S3"] if t.get("solved")]
    s1_solved_traces = [t for t in seeds["S1"] if t.get("solved")]
    print(f"  S3 n_solved={len(s3_solved_traces)}, S1 n_solved={len(s1_solved_traces)}")
    subsample_basin = []
    for trial in range(20):
        idx = rng.choice(len(s3_solved_traces), size=n_target, replace=False)
        subsample = [s3_solved_traces[i]["actions"][:H] for i in idx]
        # compute per-step entropy
        per_t_H = []
        for t_idx in [5, 6]:
            acts_t = [al[t_idx] for al in subsample if t_idx < len(al)]
            c = Counter(acts_t)
            vocab = decomp["S3"]["vocab"]
            dist = np.array([c.get(v, 0) for v in vocab]) / max(sum(c.values()), 1)
            per_t_H.append(entropy(dist))
        in_basin = (per_t_H[0] - per_t_H[1]) > 0
        subsample_basin.append(in_basin)
    print(f"  Subsample-of-S3 to n=339, 20 trials: basin-preserved in {sum(subsample_basin)}/20 trials")
    print(f"  (expect: 20/20 if basin is seed-intrinsic)")
    # Now do the reverse: bootstrap S1 up to n=370 and check basin
    print(f"\n  Reverse test: bootstrap S1 up to n={len(s3_solved_traces)} (S3 size), 20 trials:")
    s1_bootstrap_basin = []
    for trial in range(20):
        idx = rng.choice(len(s1_solved_traces), size=len(s3_solved_traces), replace=True)
        subsample = [s1_solved_traces[i]["actions"][:H] for i in idx]
        per_t_H = []
        for t_idx in [5, 6]:
            acts_t = [al[t_idx] for al in subsample if t_idx < len(al)]
            c = Counter(acts_t)
            vocab = decomp["S1"]["vocab"]
            dist = np.array([c.get(v, 0) for v in vocab]) / max(sum(c.values()), 1)
            per_t_H.append(entropy(dist))
        in_basin = (per_t_H[0] - per_t_H[1]) > 0
        s1_bootstrap_basin.append(in_basin)
    print(f"  Bootstrap-of-S1 to n={len(s3_solved_traces)}, 20 trials: basin-preserved in {sum(s1_bootstrap_basin)}/20 trials")
    print(f"  (expect: 0/20 — S1 stays in no-flip basin)")
    print()

    # === [H6] ENTROPY-ESTIMATOR ROBUSTNESS ===
    print("=== [H6] Basin diagnostic robustness to entropy-estimator choice ===")
    print("  Per estimator, basin-preserved (sign>0) per seed:")
    estimators = {
        "Shannon H": lambda p: entropy(p),
        "Renyi-2 H": lambda p: renyi_entropy(p, 2.0),
        "Simpson-1-Simpson": lambda p: -np.log(simpson_concentration(p)),
        "Hill-N1 (eff_n)": lambda p: np.log(effective_n(p)),
    }
    for ename, efunc in estimators.items():
        basin_per_seed = {}
        for sname in seeds:
            steps = decomp[sname]["steps"]
            if len(steps) >= 7:
                d5 = np.array([steps[5]["dist"].get(v, 0) for v in decomp[sname]["vocab"]])
                d6 = np.array([steps[6]["dist"].get(v, 0) for v in decomp[sname]["vocab"]])
                e5 = efunc(d5)
                e6 = efunc(d6)
                basin_per_seed[sname] = (e5 - e6) > 0
        print(f"    {ename:30s}: S1={basin_per_seed.get('S1')} S2={basin_per_seed.get('S2')} S3={basin_per_seed.get('S3')}")
    print()

    # === SYNTHESIZE / OUTPUT ===
    summary = {
        "config": {
            "name": "C56 Entropy-Source Decomposition",
            "strategy": "within-step-entropy-source-decomposition x action-concentration x effective-n x per-action-redistribution",
            "parent_node": "N55",
        },
        "seeds": {},
    }
    for sname in seeds:
        steps = decomp[sname]["steps"]
        summary["seeds"][sname] = {
            "n_solved": decomp[sname]["n_solved"],
            "vocab": decomp[sname]["vocab"],
            "H_per_step": [s["H"] for s in steps],
            "max_p_per_step": [s["max_p"] for s in steps],
            "Gini_per_step": [s["Gini"] for s in steps],
            "Simpson_per_step": [s["Simpson"] for s in steps],
            "eff_n_per_step": [s["eff_n"] for s in steps],
            "renyi2_eff_n_per_step": [s["renyi2_eff_n"] for s in steps],
            "renyi05_eff_n_per_step": [s["renyi05_eff_n"] for s in steps],
            "argmax_per_step": [s["argmax"] for s in steps],
            "argmax_p_per_step": [s["argmax_p"] for s in steps],
            "H_diff_t5_minus_t6": steps[5]["H"] - steps[6]["H"],
            "in_basin": (steps[5]["H"] - steps[6]["H"]) > 0,
        }
    summary["synth_null"] = {
        "n_episodes": n_synth,
        "H_per_step": [s["H"] for s in synth_steps],
        "H_diff_t5_minus_t6": synth_h5 - synth_h6,
    }
    summary["subsample_S3_to_n339_basin_preserved_count"] = sum(subsample_basin)
    summary["subsample_S3_total_trials"] = len(subsample_basin)
    summary["bootstrap_S1_to_n370_basin_preserved_count"] = sum(s1_bootstrap_basin)
    summary["bootstrap_S1_total_trials"] = len(s1_bootstrap_basin)
    summary["per_action_delta_t5_minus_t6"] = {
        sname: {a: float(d) for a, d in basin_mechanism[sname]} for sname in seeds
    }

    out_path = ROOT / "outputs/run56_c56_entropy_source_decomposition.jsonl"
    with open(out_path, "w") as f:
        for rec in [summary["config"], summary]:
            f.write(json.dumps(rec) + "\n")
    print(f"=== Outputs written to {out_path} ===")
    return summary


if __name__ == "__main__":
    main()