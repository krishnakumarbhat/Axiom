"""C67 Truncation-Artifact Mechanism Test on the C66 Per-Step JSD(t) Monotonicity.

C66 found that per-step JSD(P_solved[t] || P_unsolved[t]) MONOTONICALLY INCREASES from t=0 (~0.08)
to t=14 (1.0) on every seed of the Qwen2.5-Math-1.5B + QLoLA rollout distribution. The C66
worklog explicitly proposed: investigate WHY per-step JSD(t) is monotonically increasing from t=0
to t=14, hypothesize the terminal-step JSD=1.0 is a TRUNCATION ARTIFACT (SOLVED trajectories
terminate early, UNSOLVED do not) so the action distribution at t=14 is structurally different
because SOLVED trajectories have already terminated there.

DATA SUMMARY (C66 evidence):
  - 1800 trajectories across 3 seeds (S1/S2/S3 600 each)
  - 1088/1800 SOLVED trajectories are TRUNCATED (terminated before H=15, len < 15)
  - 712/1800 UNSOLVED trajectories run the FULL 15 steps
  - At t=14: very few SOLVED trajectories are still active (most have terminated by then);
              all 712 UNSOLVED are still active
  - The per-step JSD at large t is therefore computed over SHRINKING SOLVED samples and
    STABLE UNSOLVED samples

C67 PRIMARY HYPOTHESIS (TRUNCATION-ARTIFACT):
  The C66 monotonic JSD(t) is a SHRINKING-SAMPLE ARTIFACT, not a policy mechanism.
  Formal test: under iid-uniform-on-active-trajectories null with shrinking n_S(t), the
  sample-JSD between P_S(t) (small) and P_U(t) (large) is dominated by the smaller sample
  variance -- the JSD should INCREASE as n_S(t) DECREASES purely from the variance gap,
  even when both populations are drawn from the SAME distribution.

  Test statistic: TRUNCATION-INDICATOR tau(t) = JSD(t) / sqrt(1 / min(n_S(t), n_U(t)))
  - under pure truncation artifact: tau(t) is approximately CONSTANT in t (the JSD scales
    with 1/sqrt(n) of the smaller sample)
  - under policy-mechanism (C66 retained): tau(t) INCREASES with t (true differentiation grows
    faster than the sample-size artifact)

C67 ALTERNATIVE (COUNTER-CONTROL):
  The within-step action distribution P_U(t) on UNSOLVED trajectories is also noisy at large t
  but n_U(t) = 712 throughout, so its variance floor is the BASELINE. The JSD between
  P_S(t) and P_U(t) is bounded by the variance of P_S(t) (the smaller sample) at the
  SHRINKING-SAMPLE limit. Therefore a TRUNCATION-CONTROLLED JSD: define the matched-sample
  JSD where we subsample SOLVED down to n_U(t) at each t and recompute. If the C66 monotonic
  pattern SURVIVES the matched-sample JSD, it is a policy mechanism. If it FLATTENS or
  INVERTS, it is a truncation artifact.

C67 HYPOTHESES:
  [H1] TRUNCATION-INDICATOR tau(t) IS APPROXIMATELY CONSTANT IN t on every seed:
       tau(t) varies by <50% across t=0..14 (within 1.5x envelope) -- STRONG EVIDENCE the
       JSD(t) increase is sample-size driven.
  [H2] n_S(t) MONOTONICALLY DECREASES in t on every seed (truncation geometry is real):
       1088/1088 SOLVED have len > 0; far fewer have len > 14.
  [H3] MATCHED-SAMPLE JSD: when SOLVED is subsampled to n_U(t) at each t, the JSD(t)
       monotonicity pattern is REDUCED OR INVERTED -- the C66 monotonicity is sample-size
       dominated.
  [H4] C66 STRUCTURAL FINDING #5 (terminal JSD=1.0) is a SAMPLE-EMPTY ARTIFACT: at t=14,
       n_S(t) is so small that P_S(t) is essentially a delta function (the action that
       triggered the LAST surviving SOLVED solve), giving JSD=1.0 trivially.
  [H5] iid NULL under uniform policy: shuffle SOLVED/UNSOLVED labels and recompute JSD(t);
       the C66 monotonic pattern DISAPPEARS under the null (truncation is the cause, not
       a per-step policy difference).

PROTOCOL:
  - Load 1800 trajectories from taylor_derivation_traces.jsonl + taylor_traces_r2.jsonl +
    taylor_traces_r3.jsonl
  - For each (seed, t) cell compute n_S(t), n_U(t), P_S(t) on active-at-t SOLVED, P_U(t) on
    active-at-t UNSOLVED, JSD(t) = JSD(P_S(t) || P_U(t))
  - Truncation-indicator tau(t) = JSD(t) / sqrt(1/min(n_S(t), n_U(t)))
  - Matched-sample JSD: subsample SOLVED with replacement to n_U(t) size, recompute JSD;
    average over 1000 trials
  - iid null: shuffle SOLVED/UNSOLVED labels, recompute JSD
  - All tests: deterministic given the input data + numpy RNG seed=2026
"""
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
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
assert len(VOCAB) == 7
assert all(os.path.exists(p) for p in TRACE_FILES.values()), f"Missing: {TRACE_FILES}"


def shannon_entropy_from_counts(counts):
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return h


def jsd_nats(p_counts, q_counts):
    """JSD in NATS (not base-2) between two Counter-like dicts."""
    keys = set(p_counts.keys()) | set(q_counts.keys())
    p_total = sum(p_counts.values()) or 1
    q_total = sum(q_counts.values()) or 1
    p = {k: p_counts.get(k, 0) / p_total for k in keys}
    q = {k: q_counts.get(k, 0) / q_total for k in keys}
    m = {k: 0.5 * (p[k] + q[k]) for k in keys}
    kl_pm = sum(p[k] * math.log(p[k] / m[k]) for k in keys if p[k] > 0)
    kl_qm = sum(q[k] * math.log(q[k] / m[k]) for k in keys if q[k] > 0)
    return 0.5 * (kl_pm + kl_qm)


def jsd_from_pq_arrays(p_arr, q_arr):
    """JSD in nats from two numpy arrays (sum to 1 each)."""
    p = np.asarray(p_arr, dtype=np.float64)
    q = np.asarray(q_arr, dtype=np.float64)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.where(p > 0, np.log(p / np.where(m > 0, m, 1e-12)), 0.0))
    kl_qm = np.sum(q * np.where(q > 0, np.log(q / np.where(m > 0, m, 1e-12)), 0.0))
    return 0.5 * (kl_pm + kl_qm)


def load_trajectories(path):
    trajs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            trajs.append((bool(r.get("solved", False)), r.get("actions", [])))
    return trajs


def per_step_action_dist(trajs, t):
    """Return (P_S[t], P_U[t]) as numpy arrays of length 7 (vocab).
    P_S[t] is computed over SOLVED trajectories that have >= t+1 actions (active at step t).
    P_U[t] over UNSOLVED trajectories that have >= t+1 actions.
    """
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


def matched_sample_jsd(trajs, t, rng, n_trials=1000):
    """Subsample SOLVED active-at-t down to n_U(t) size; recompute JSD. Returns mean JSD."""
    p_s, p_u, n_s, n_u = per_step_action_dist(trajs, t)
    if n_s == 0 or n_u == 0:
        return float("nan")
    # gather SOLVED actions at step t (active)
    s_actions = []
    for solved, actions in trajs:
        if solved and len(actions) > t and actions[t] in VOCAB_IDX:
            s_actions.append(VOCAB_IDX[actions[t]])
    s_arr = np.array(s_actions, dtype=np.int64)
    p_u_n = p_u / p_u.sum()
    jsds = []
    for _ in range(n_trials):
        sub = rng.choice(s_arr, size=n_u, replace=(n_s < n_u))
        p_sub = np.zeros(7, dtype=np.float64)
        for idx in sub:
            p_sub[idx] += 1
        jsds.append(jsd_from_pq_arrays(p_sub, p_u_n))
    return float(np.mean(jsds)), float(np.std(jsds))


def iid_null_jsd(trajs, t, rng, n_trials=200):
    """Shuffle SOLVED/UNSOLVED labels preserving marginals; recompute JSD. Returns mean JSD."""
    p_s, p_u, n_s, n_u = per_step_action_dist(trajs, t)
    if n_s == 0 or n_u == 0:
        return float("nan")
    all_actions = []
    all_labels = []
    for solved, actions in trajs:
        if len(actions) > t and actions[t] in VOCAB_IDX:
            all_actions.append(VOCAB_IDX[actions[t]])
            all_labels.append(1 if solved else 0)
    a_arr = np.array(all_actions, dtype=np.int64)
    l_arr = np.array(all_labels, dtype=np.int64)
    jsds = []
    for _ in range(n_trials):
        shuf = rng.permutation(l_arr)
        s_idx = np.where(shuf == 1)[0]
        u_idx = np.where(shuf == 0)[0]
        p_s = np.zeros(7, dtype=np.float64)
        p_u = np.zeros(7, dtype=np.float64)
        for i in s_idx:
            p_s[a_arr[i]] += 1
        for i in u_idx:
            p_u[a_arr[i]] += 1
        if p_s.sum() == 0 or p_u.sum() == 0:
            continue
        jsds.append(jsd_from_pq_arrays(p_s, p_u))
    return float(np.mean(jsds)), float(np.std(jsds))


def main():
    t0 = time.time()
    rng = np.random.default_rng(20260904)
    summary_records = []
    per_step_records = []
    hypothesis_records = []

    for sname, path in TRACE_FILES.items():
        trajs = load_trajectories(path)
        n_solved = sum(1 for s, _ in trajs if s)
        n_unsolved = sum(1 for s, _ in trajs if not s)
        print(f"[{sname}] loaded {len(trajs)} trajs: SOLVED={n_solved} UNSOLVED={n_unsolved}")

        # n_S(t) and n_U(t) at every t
        n_s_t = []
        n_u_t = []
        for t in range(H_TRAJ):
            _, _, ns, nu = per_step_action_dist(trajs, t)
            n_s_t.append(ns)
            n_u_t.append(nu)
        print(f"  n_S(t)={n_s_t}")
        print(f"  n_U(t)={n_u_t}")

        # empirical per-step JSD(t)
        jsd_t = []
        for t in range(H_TRAJ):
            ps, pu, ns, nu = per_step_action_dist(trajs, t)
            if ns == 0 or nu == 0:
                jsd_t.append(float("nan"))
                continue
            jsd_t.append(jsd_from_pq_arrays(ps, pu))
        print(f"  JSD(t)={[round(x, 5) if not math.isnan(x) else 'nan' for x in jsd_t]}")

        # H1: TRUNCATION-INDICATOR tau(t) = JSD(t) / sqrt(1/min(n_S(t), n_U(t)))
        tau_t = []
        for t in range(H_TRAJ):
            if math.isnan(jsd_t[t]) or min(n_s_t[t], n_u_t[t]) == 0:
                tau_t.append(float("nan"))
                continue
            tau_t.append(jsd_t[t] / math.sqrt(1.0 / min(n_s_t[t], n_u_t[t])))
        print(f"  tau(t)={[round(x, 4) if not math.isnan(x) else 'nan' for x in tau_t]}")

        # H2: n_S(t) monotonic non-increasing in t
        h2_monotone = all(n_s_t[t] <= n_s_t[t - 1] for t in range(1, H_TRAJ) if n_s_t[t - 1] > 0)

        # H1 tau envelope: max(tau) / min(tau) over t where defined
        tau_clean = [x for x in tau_t if not math.isnan(x) and x > 0]
        h1_envelope = max(tau_clean) / max(min(tau_clean), 1e-12) if len(tau_clean) >= 2 else float("inf")

        # H3: matched-sample JSD (SOLVED subsampled to n_U(t))
        print(f"  computing matched-sample JSD (1000 trials/t)...")
        ms_mean = []
        ms_std = []
        for t in range(H_TRAJ):
            if n_u_t[t] == 0 or n_s_t[t] == 0:
                ms_mean.append(float("nan"))
                ms_std.append(float("nan"))
                continue
            m, s = matched_sample_jsd(trajs, t, rng, n_trials=1000)
            ms_mean.append(m)
            ms_std.append(s)
        print(f"  matched-sample JSD mean={[round(x, 5) if not math.isnan(x) else 'nan' for x in ms_mean]}")

        # H4: terminal JSD = 1.0 + n_S(14) is very small
        h4_n_s_14 = n_s_t[H_TRAJ - 1]
        h4_terminal_jsd = jsd_t[H_TRAJ - 1] if not math.isnan(jsd_t[H_TRAJ - 1]) else None

        # H5: iid null JSD
        print(f"  computing iid null JSD (200 trials/t)...")
        in_mean = []
        in_std = []
        for t in range(H_TRAJ):
            if n_u_t[t] == 0 or n_s_t[t] == 0:
                in_mean.append(float("nan"))
                in_std.append(float("nan"))
                continue
            m, s = iid_null_jsd(trajs, t, rng, n_trials=200)
            in_mean.append(m)
            in_std.append(s)
        print(f"  iid null JSD mean={[round(x, 5) if not math.isnan(x) else 'nan' for x in in_mean]}")

        # H3: matched-sample JSD monotonicity check
        h3_ms_monotone = all(
            (ms_mean[t] <= ms_mean[t - 1] + 1e-6) or math.isnan(ms_mean[t]) or math.isnan(ms_mean[t - 1])
            for t in range(1, H_TRAJ)
        )
        # H5: real JSD vs iid null JSD at large t
        h5_real_dominates_null_at_t14 = (
            not math.isnan(jsd_t[H_TRAJ - 1]) and not math.isnan(in_mean[H_TRAJ - 1])
            and jsd_t[H_TRAJ - 1] > in_mean[H_TRAJ - 1] + 2 * (in_std[H_TRAJ - 1] + 1e-12)
        )

        per_step_records.append({
            "seed": sname,
            "n_solved": n_solved,
            "n_unsolved": n_unsolved,
            "n_S_t": n_s_t,
            "n_U_t": n_u_t,
            "JSD_t": jsd_t,
            "tau_t": tau_t,
            "matched_sample_JSD_mean": ms_mean,
            "matched_sample_JSD_std": ms_std,
            "iid_null_JSD_mean": in_mean,
            "iid_null_JSD_std": in_std,
        })
        hypothesis_records.append({
            "seed": sname,
            "H1_tau_envelope_max_over_min": h1_envelope,
            "H1_tau_envelope_lt_1.5x": h1_envelope < 1.5,
            "H2_n_S_t_monotone_nonincreasing": h2_monotone,
            "H3_matched_sample_JSD_monotone": h3_ms_monotone,
            "H4_n_S_14": h4_n_s_14,
            "H4_terminal_JSD_14": h4_terminal_jsd,
            "H5_real_dominates_null_at_t14": bool(h5_real_dominates_null_at_t14),
        })
        print(f"  H1 tau envelope: {h1_envelope:.3f} (<1.5 = truncation dominates)")
        print(f"  H2 n_S(t) monotone: {h2_monotone}")
        print(f"  H3 matched-sample JSD monotone: {h3_ms_monotone}")
        print(f"  H4 n_S(14)={h4_n_s_14}, terminal JSD(14)={h4_terminal_jsd}")
        print(f"  H5 real > null+2SE at t=14: {h5_real_dominates_null_at_t14}")

    # cross-seed summary
    print("\n=== CROSS-SEED SUMMARY ===")
    h1_pass = sum(1 for h in hypothesis_records if h["H1_tau_envelope_lt_1.5x"])
    h2_pass = sum(1 for h in hypothesis_records if h["H2_n_S_t_monotone_nonincreasing"])
    h3_pass = sum(1 for h in hypothesis_records if h["H3_matched_sample_JSD_monotone"])
    h5_pass = sum(1 for h in hypothesis_records if h["H5_real_dominates_null_at_t14"])
    print(f"H1 tau-envelope<1.5x: {h1_pass}/3")
    print(f"H2 n_S(t) monotone: {h2_pass}/3")
    print(f"H3 matched-sample JSD monotone: {h3_pass}/3")
    print(f"H5 real > iid null+2SE at t=14: {h5_pass}/3")

    # verdict
    n_s_at_14_min = min(h["H4_n_S_14"] for h in hypothesis_records)
    terminal_jsds = [h["H4_terminal_JSD_14"] for h in hypothesis_records if h["H4_terminal_JSD_14"] is not None]
    terminal_jsd_min = min(terminal_jsds) if terminal_jsds else None
    print(f"\nMin n_S(14) across seeds: {n_s_at_14_min}")
    print(f"Min terminal JSD(14) across seeds: {terminal_jsd_min}")

    # write outputs
    out_jsonl = os.path.join(OUTPUT_DIR, "run67_c67_truncation_artifact.jsonl")
    with open(out_jsonl, "w") as f:
        f.write(json.dumps({"type": "config", "H_TRAJ": H_TRAJ, "VOCAB": VOCAB,
                            "n_matched_trials": 1000, "n_iid_null_trials": 200,
                            "rng_seed": 20260904}) + "\n")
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
            return v
        for rec in per_step_records:
            f.write(json.dumps({"type": "per_step", **_clean(rec)}) + "\n")
        for rec in hypothesis_records:
            f.write(json.dumps({"type": "hypothesis", **_clean(rec)}) + "\n")
        f.write(json.dumps({
            "type": "summary",
            "H1_pass": h1_pass, "H2_pass": h2_pass, "H3_pass": h3_pass, "H5_pass": h5_pass,
            "min_n_S_14": n_s_at_14_min, "min_terminal_JSD_14": terminal_jsd_min,
            "elapsed_sec": time.time() - t0,
        }) + "\n")
    print(f"\nwrote {out_jsonl}")
    print(f"elapsed: {time.time() - t0:.1f}s")

    return 0


if __name__ == "__main__":
    sys.exit(main())
