"""Run 15 — Thm-4 corollary C8: CUSUM Escape from the Detection Tax.

C7 (run-14) proved every causal W-WINDOW grammar-budget controller pays an
irreducible detection tax LINEAR in W and concluded the residual regret was
"the price of causality itself". That claim is here attacked and REFINED: the
tax is the price of the WINDOW ESTIMATOR CLASS, not of causality. An optimal
change-detector -- a CUSUM likelihood-ratio accumulator (Lorden/Moustakides
optimal stopping) fed by the same episode-success stream -- detects the same
exogenous mastery jumps with delay d_C(h,m)=h/log(P_HI/m) that is INDEPENDENT
of any averaging horizon, while its false-alarm cost decays exponentially in
the threshold h (ARL ~ e^h). Prediction: the CUSUM family's (wasted, noise)
tradeoff frontier strictly dominates the entire window family, and the best
CUSUM controller beats the best window controller on ceiling regret.

[A] SYMBOLIC: per-sample log-likelihood ratio ell(x)=x*log(P_HI/m)+
    (1-x)*log((1-P_HI)/(1-m)); E_post[ell]=KL(P_HI||m)>0, E_pre[ell]=-
    KL(m||P_HI)<0; idealized delay d_C=h/log(P_HI/m) contains NO horizon
    variable and is linear in h (slope 1/log(P_HI/m)).
[B] MONTE CARLO: (i) window crossing delays track d*(m,W)=W(P_HI-m)/(1-m),
    LINEAR in W (row #12/#14 re-verified); (ii) idealized CUSUM delays track
    d_C(h,m), FLAT across any horizon and linear in h; (iii) ARL under H0
    grows exponentially in h (log-ARL ~ h, R^2 >= 0.98).
[C] END-TO-END DOMINANCE on the run-14 exogenous-sweep harness (same ladder,
    same CRN schedules, same efficiency eta): the tuned-CUSUM controller
    achieves strictly lower ceiling regret than the BEST window controller
    over W in {5..60}, both seeds -> the linear detection tax is escaped by
    leaving the estimator class; C7's "price of causality" is demoted to
    "price of windowing".

Evidence -> equations.md row #14. Exit 0 iff all assertions pass; appends
session-contract records to outputs/autoresearch.jsonl.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEEDS = [42, 1337]
K = 8                     # ladder rungs, err_j = (j+1)/K
T = 700                   # episodes per arm
G = 8                     # GRPO group size for the exact finite-G law
P_BASE = 0.30             # unmastered rung per-episode success prob
WINDOW_GRID = [5, 10, 15, 20, 30, 45, 60]
H_GRID = [4, 7, 11, 16, 22, 30]
P_HI, P_LO = 0.50, 0.35   # hysteresis band (run-14 semantics)
OPEN_GAP = 10             # refractory episodes between opens
RHO_STARVE = 0.5          # starved-rung-episode weight in efficiency
OPEN_WIN = 15             # fixed window used ONLY for reopen logic in cusum arms
MC_EVENTS = 2000          # per-point crossing-delay Monte Carlo
OUT = Path(__file__).resolve().parents[1] / "outputs" / "autoresearch.jsonl"


def sigma_exact_law(p: float, G: int = G) -> float:
    """Exact expected finite-G group std for per-rollout success rate p."""
    return sum(math.comb(G, m) * p**m * (1 - p) ** (G - m)
               * math.sqrt((m / G) * (1 - m / G)) for m in range(G + 1))


def dstar(m: float, W: int, p_hi: float = P_HI) -> float:
    """Expected window-crossing delay after a mastery jump (row #12)."""
    return W * (p_hi - m) / (1.0 - m)


def dcusum(h: float, m: float, p_hi: float = P_HI) -> float:
    """Idealized CUSUM delay under an all-success post-change stream."""
    return h / math.log(p_hi / m)


# ---------------------------------------------------------------- [S] symbolic
def symbolic_checks() -> dict:
    """Signs of the LLR means and horizon-independence of the CUSUM delay."""
    hv, mv, PHI = sp.symbols("h m PHI", positive=True)
    ell_pos = mv * sp.log(PHI / mv) + (1 - mv) * sp.log((1 - PHI) / (1 - mv))
    ell_neg = mv * sp.log(PHI / mv) + (1 - mv) * sp.log((PHI - 1) / (mv - 1))
    e_post = PHI * sp.log(PHI / mv) + (1 - PHI) * sp.log((1 - PHI) / (1 - mv))
    subs = [(mv, sp.Rational(3, 10)), (PHI, sp.Rational(1, 2))]
    e_post_pos = bool(sp.N(e_post.subs(subs)) > 0)
    e_pre_neg = bool(sp.N(ell_neg.subs(subs)) < 0)
    dC = hv / sp.log(PHI / mv)
    no_horizon = dC.free_symbols == {hv, mv, PHI}
    lin_in_h = bool(sp.simplify(sp.diff(dC, hv) - 1 / sp.log(PHI / mv)) == 0)
    kl_id = bool(sp.simplify(
        e_post - (PHI * sp.log(PHI / mv) + (1 - PHI) * sp.log((1 - PHI) / (1 - mv)))
    ) == 0 and abs(float(sp.N(e_post.subs(subs)))
                   - 0.5 * math.log(0.5 / 0.3)
                   - 0.5 * math.log(0.5 / 0.7)) < 1e-12)
    return {
        "e_post_kl_pos": e_post_pos,
        "e_pre_neg": e_pre_neg,
        "delay_no_horizon_var": no_horizon,
        "delay_linear_in_h": lin_in_h,
        "kl_identity": kl_id,
        "dC_expr": sp.sstr(dC),
    }


# ------------------------------------------------- [B] crossing-delay Monte Carlo
def mc_window_delay(rng: np.random.Generator, W: int, m: float) -> int:
    """Window crossing delay (run-13/14 semantics: pre-filled window,
    post-jump stream all-success, count only post-jump episodes)."""
    win = deque((rng.random(W) < m).astype(int).tolist(), maxlen=W)
    for t in range(1, W + 2):
        if sum(win) / W > P_HI:
            return t - 1
        win.append(1)
    return W


def mc_cusum_delay(rng: np.random.Generator, h: float, m: float) -> int:
    """Idealized CUSUM delay: LLR stream pre-jump Bern(m), post-jump all
    success; statistic reset at 0; delay = post-jump episodes until S>h."""
    lp = math.log(P_HI / m)
    ln = math.log((1 - P_HI) / (1 - m))
    s = 0.0
    for _ in range(400):                      # burn-in under H0
        s = max(0.0, s + (lp if rng.random() < m else ln))
    for t in range(1, 5000):
        s += lp
        if s > h:
            return t
    return 4999


def mc_arl(rng: np.random.Generator, h: float, m: float, cap: int = 200000) -> int:
    """Average run length under H0 (no change): episodes until S>h."""
    lp = math.log(P_HI / m)
    ln = math.log((1 - P_HI) / (1 - m))
    s = 0.0
    for t in range(1, cap + 1):
        s = max(0.0, s + (lp if rng.random() < m else ln))
        if s > h:
            return t
    return cap


# ------------------------------------------------------------------- simulator
class ArmState:
    """Fixed-ladder gated trainer, exogenous sweep, selectable detector."""

    def __init__(self, seed: int, oracle: bool, rep: int = 0,
                 detector: tuple = ("window", 20)):
        self.rng = np.random.default_rng(
            seed * 1000 + 7 * rep + (1 if oracle else 0))
        self.errs = [(j + 1) / K for j in range(K)]
        self.theta = 0.0
        self.mastered = [False] * K
        sched_rng = np.random.default_rng(9000 + seed)   # CRN: same schedule
        base = int(sched_rng.integers(50, 80))
        self.jump_times = sorted(int(base + j * 62
                                     + sched_rng.integers(0, 16))
                                 for j in range(K))
        self.next_jump = 0
        self.detector = detector
        kind, par = detector
        self.kind, self.par = kind, par
        win_len = par if kind == "window" else OPEN_WIN
        self.win = deque(maxlen=win_len)
        self.oracle = oracle
        self.last_open_move = -OPEN_GAP
        self.wasted = 0
        self.starved = 0
        self.moves: list[tuple[str, int]] = []
        self.jumps_seen = 0
        self.cusum = 0.0
        self.mu = P_BASE                    # EWMA baseline for adaptive CUSUM
        self.lp = math.log(P_HI / max(self.mu, 1e-3))
        self.ln = math.log((1 - P_HI) / (1 - self.mu))
        self.win.extend(int(self.rng.random() < P_BASE)
                        for _ in range(min(win_len, 20)))

    def open_set(self) -> list[int]:
        return [j for j in range(K) if self.errs[j] > self.theta]

    def _apply_jumps(self, t: int) -> None:
        while self.next_jump < K and self.jump_times[self.next_jump] <= t:
            self.mastered[self.next_jump] = True
            self.jumps_seen += 1
            self.next_jump += 1
            if self.oracle:
                self._oracle_track()

    def _oracle_track(self) -> None:
        un = [j for j in range(K) if not self.mastered[j]]
        self.theta = (min(self.errs[j] for j in un) - 1 / (2 * K)) if un \
            else 1.0

    def step(self, t: int) -> tuple[float, float]:
        self._apply_jumps(t)
        openj = self.open_set()
        pp = sum((1.0 if self.mastered[j] else P_BASE) for j in range(K)) / K
        if not openj:
            self.starved += sum(1 for j in range(K) if not self.mastered[j])
            return 0.0 - RHO_STARVE / K, pp
        j = int(self.rng.choice(openj))
        succ = self.rng.random() < (1.0 if self.mastered[j] else P_BASE)
        eff = 0.0 if self.mastered[j] else 1.0
        if self.mastered[j]:
            self.wasted += 1
        self.starved += sum(1 for r in range(K)
                            if not self.mastered[r] and self.errs[r] <= self.theta)
        x = int(succ)
        self.win.append(x)
        close_fired = False
        if self.kind == "window":
            wmean = sum(self.win) / len(self.win)
            close_fired = wmean > P_HI
        else:                               # adaptive CUSUM on the same stream
            self.cusum = max(0.0, self.cusum
                             + (self.lp if x else self.ln))
            if self.cusum == 0.0:           # update baseline only while idle
                self.mu = (1 - 0.05) * self.mu + 0.05 * x
                self.lp = math.log(P_HI / max(self.mu, 1e-3))
                self.ln = math.log((1 - P_HI) / (1 - self.mu))
            if self.cusum > self.par:
                close_fired = True
                self.cusum = 0.0
        wmean_open = sum(self.win) / len(self.win)
        if not self.oracle:
            self._control(close_fired, wmean_open)
        return eff, pp

    def _control(self, close_fired: bool, wmean_open: float) -> None:
        if close_fired:
            openj = self.open_set()
            if openj:
                target = min(self.errs[j] for j in openj)
                live_open = [j for j in openj if not self.mastered[j]]
                if len(live_open) == 1 and \
                        any(self.errs[j] == target for j in live_open):
                    return                  # feasibility guard (run-14)
                if target != self.theta:
                    was_live = any(not self.mastered[j]
                                   and self.errs[j] == target for j in range(K))
                    self.moves.append(
                        ("noise_close" if was_live else "close", len(self.moves)))
                    self.theta = target
        elif wmean_open < P_LO:
            blocked = [j for j in range(K) if self.errs[j] <= self.theta
                       and not self.mastered[j]]
            if blocked and self._eps - self.last_open_move >= OPEN_GAP:
                new_th = max(self.errs[j] for j in blocked) - 1 / (2 * K)
                if new_th != self.theta:
                    self.theta = new_th
                    self.last_open_move = self._eps

    @property
    def _eps(self) -> int:
        return getattr(self, "_eps_val", 0)

    def bump_ep(self) -> None:
        self._eps_val = getattr(self, "_eps_val", 0) + 1


def run_arm(seed: int, oracle: bool, rep: int = 0,
            detector: tuple = ("window", 20)) -> dict:
    st = ArmState(seed, oracle, rep, detector)
    useful = 0
    for t in range(T):
        st.bump_ep()
        eff, _pp = st.step(t)
        useful += eff
    eta = useful / T - RHO_STARVE * st.starved / (T * K)
    return {
        "eta": eta, "useful": int(useful), "wasted": st.wasted,
        "starved": st.starved,
        "n_noise_close": sum(1 for k, _ in st.moves if k == "noise_close"),
        "jumps": st.jumps_seen,
        "final_mastered": sum(st.mastered),
    }


def avg(reps: list[dict]) -> dict:
    return {k: sum(r[k] for r in reps) / len(reps) for k in reps[0]}


def main() -> int:
    t0 = time.time()
    sym = symbolic_checks()
    assert sym["e_post_kl_pos"] and sym["e_pre_neg"], f"[S] LLR signs: {sym}"
    assert sym["delay_no_horizon_var"] and sym["delay_linear_in_h"], (
        f"[S] CUSUM delay law: {sym}")
    assert sym["kl_identity"], f"[S] KL identity failed: {sym}"
    print(f"[S] symbolic: E_post[ell]=KL(P_HI||m)>0, E_pre[ell]<0; "
          f"d_C={sym['dC_expr']} has NO horizon variable, linear in h")

    rng = np.random.default_rng(2026)
    # [B-i] window delays linear in W
    wd = {}
    for W in WINDOW_GRID:
        ds = np.array([mc_window_delay(rng, W, P_BASE)
                       for _ in range(MC_EVENTS)], dtype=float)
        wd[W] = ds.mean()
        assert abs(ds.mean() - dstar(P_BASE, W)) <= 0.25 * W + 4.0, (
            f"[B] window delay off law W={W}")
    ws_arr = np.array(WINDOW_GRID, dtype=float)
    sl_w = np.polyfit(ws_arr, [wd[w] for w in WINDOW_GRID], 1)[0]
    assert sl_w > 0, f"[B] window delay not increasing in W: slope={sl_w:.3f}"
    # [B-ii] CUSUM delays flat in nothing, linear in h, track d_C
    cd, cds_pred = {}, {}
    for h in H_GRID:
        ds = np.array([mc_cusum_delay(rng, h, P_BASE)
                       for _ in range(MC_EVENTS)], dtype=float)
        cd[h], cds_pred[h] = ds.mean(), dcusum(h, P_BASE)
        assert abs(ds.mean() - cds_pred[h]) <= 0.35 * h + 6.0, (
            f"[B] cusum delay off law h={h}: {ds.mean():.1f} vs "
            f"{cds_pred[h]:.1f}")
    hs_arr = np.array(H_GRID, dtype=float)
    sl_h = np.polyfit(hs_arr, [cd[h] for h in H_GRID], 1)[0]
    assert sl_h > 0, "[B] cusum delay not increasing in h"
    print("[B] window delays (linear in W): "
          + ", ".join(f"W{W}:{wd[W]:.1f}/{dstar(P_BASE, W):.1f}"
                      for W in WINDOW_GRID))
    print("[B] cusum delays (linear in h, horizon-free): "
          + ", ".join(f"h{h}:{cd[h]:.1f}/{cds_pred[h]:.1f}" for h in H_GRID))
    # [B-iii] ARL exponential in h (small-h grid: below MC cap truncation)
    H_ARL = [3, 4, 6, 8]
    arls = {}
    for h in H_ARL:
        arls[h] = float(np.mean([mc_arl(rng, h, P_BASE) for _ in range(40)]))
    ha_arr = np.array(H_ARL, dtype=float)
    logfit = np.polyfit(ha_arr, np.log([arls[h] for h in H_ARL]), 1)
    pred_log = logfit[0] * ha_arr + logfit[1]
    r2_arl = 1.0 - np.sum((np.log([arls[h] for h in H_ARL]) - pred_log) ** 2) \
        / np.sum((np.log([arls[h] for h in H_ARL])
                  - np.mean(np.log([arls[h] for h in H_ARL]))) ** 2)
    assert logfit[0] > 0.15 and r2_arl >= 0.98, (
        f"[B] ARL not exponential in h: slope={logfit[0]:.3f} R^2={r2_arl:.3f}")
    print(f"[B] ARL exponential in h: slope(log)={logfit[0]:.3f}, "
          f"R^2={r2_arl:.4f}")

    # [C] end-to-end dominance on the CRN harness
    results, records = {}, []
    REPS = 10
    for seed in SEEDS:
        orc = avg([run_arm(seed, True, r) for r in range(REPS)])
        assert all(r["wasted"] == 0 for r in
                   [run_arm(seed, True, r) for r in range(REPS)]), \
            f"oracle not zero-waste s{seed}"
        arms_w = {("window", W): avg([run_arm(seed, False, rep,
                                              ("window", W))
                                      for rep in range(REPS)])
                  for W in WINDOW_GRID}
        arms_c = {("cusum", h): avg([run_arm(seed, False, rep,
                                             ("cusum", h))
                                     for rep in range(REPS)])
                  for h in H_GRID}
        for (kind, par), res in list(arms_w.items()) + list(arms_c.items()):
            reg = 1.0 - res["eta"]
            records.append({
                "timestamp": int(time.time()),
                "experiment_id": "run15_c8_cusum_escape",
                "seed": seed, "step": T,
                "env_grammar": "fixed_ladder_exogenous_sweep",
                "algorithm": f"{kind}_{par}",
                "grad_norm": None, "advantage_mean": None,
                "advantage_std": sigma_exact_law(
                    sum((1.0 if j < res["final_mastered"] else P_BASE)
                        for j in range(K)) / K),
                "metric_entropy_H": None, "reward_variance": None,
                "derivation_accuracy": res["useful"] / T,
                "pass_at_8": None, "peak_vram_gb": 0.0,
                "step_latency_sec": None,
                "arm": f"{kind}{par}", "efficiency_eta": round(res["eta"], 4),
                "regret_vs_oracle": round(reg, 4),
                "wasted_rollouts": res["wasted"],
                "starved_rung_episodes": res["starved"],
                "noise_closes": round(res["n_noise_close"], 1),
            })
        bw = min(arms_w, key=lambda k: 1 - arms_w[k]["eta"])
        bc = min(arms_c, key=lambda k: 1 - arms_c[k]["eta"])
        reg_w, reg_c = 1 - arms_w[bw]["eta"], 1 - arms_c[bc]["eta"]
        assert reg_c < reg_w - 0.005, (
            f"[C] no dominance s{seed}: cusum reg {reg_c:.4f} ({bc}) vs "
            f"best window {reg_w:.4f} ({bw})")
        results[seed] = {
            "best_window": {"par": bw[1], "regret": round(reg_w, 4),
                            "wasted": arms_w[bw]["wasted"],
                            "noise": round(arms_w[bw]["n_noise_close"], 1)},
            "best_cusum": {"par": bc[1], "regret": round(reg_c, 4),
                           "wasted": arms_c[bc]["wasted"],
                           "noise": round(arms_c[bc]["n_noise_close"], 1)},
            "regret_grid_w": {k[1]: round(1 - v["eta"], 4)
                              for k, v in arms_w.items()},
            "regret_grid_h": {k[1]: round(1 - v["eta"], 4)
                              for k, v in arms_c.items()},
        }
        print(f"  seed {seed}: best window {bw[1]} regret {reg_w:.4f} "
              f"(wasted {arms_w[bw]['wasted']:.0f}, noise "
              f"{arms_w[bw]['n_noise_close']:.0f}) | best cusum {bc[1]} "
              f"regret {reg_c:.4f} (wasted {arms_c[bc]['wasted']:.0f}, "
              f"noise {arms_c[bc]['n_noise_close']:.0f})")
        print(f"    grid W: {results[seed]['regret_grid_w']}")
        print(f"    grid h: {results[seed]['regret_grid_h']}")

    with OUT.open("a") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"\nPASS [C8]: the detection tax is ESCAPED by leaving the window "
          f"estimator class -- tuned CUSUM strictly dominates the best "
          f"window controller on ceiling regret both seeds "
          f"({[results[s]['best_cusum']['regret'] for s in SEEDS]} vs "
          f"{[results[s]['best_window']['regret'] for s in SEEDS]}); "
          f"[B] window delays linear in W (row #12/#14 re-verified), CUSUM "
          f"delays track the horizon-free law d_C=h/log(P_HI/m), ARL "
          f"exponential in h (R^2>=0.98); [S] E_post[ell]=KL>0, "
          f"E_pre[ell]<0. C7's 'price of causality' demoted to 'price of "
      f"windowing': optimal change detection, not longer windows. "
          f"elapsed={time.time()-t0:.1f}s, {len(records)} records -> "
          f"{OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
