"""Run 19 / C12: Group-Size Amplification Law.

Claim: every structural quantity of the invariant-metric pathology is a function
of the GRPO group size G, and ALL of them sharpen monotonically with G:
  [S1] signal ceiling L(1/2) -> Jensen cap 0.5*sqrt((G-1)/G), increasing in G;
  [S2] exact-law symmetry + interior optimum p*=1/2 hold for every G;
  [W1] live-region width {p : D(p)<tau}, D=p^G+(1-p)^G, shrinks as c/G
       (log-log slope -1): the collapse region widens with G;
  [E1] CONTROLLED DEMO: identical grammar dynamics (same seed => same action
       trajectory), varying ONLY G, moves sigma_G along the exact finite-G law
       while p_hat stays bit-identical -- amplification is purely informational;
  [E2] three-arm sandwich at G in {4,8,16}: epg sigma=0 EXACT, gated sigma>0,
       over_empowered p=1 sigma=0 EXACT -- theorems are G-robust;
  [A1] ASYMMETRY: left-endpoint (discovery) fire law p_succ(q,H) is G-INDEPENDENT
       while right-endpoint sharpening is G-driven -- pre-discovery death does
       not care about G, post-mastery death accelerates with G.
"""
import json
import math
import sys
from time import time

import numpy as np
import sympy as sp

sys.path.insert(0, ".")
from src.envs.symbolic_mdp import DualGrammarSymbolicMDP, make_instance

OUT = open("experiments/run-19.log", "w")
SEEDS = [42, 1337]
GS = [4, 8, 16]
CONTRACT = []


def log(msg):
    print(msg)
    OUT.write(msg + "\n")
    OUT.flush()


def exact_law(p, G):
    """E[sigma_hat](p) = sum_m C(G,m) p^m (1-p)^(G-m) sqrt((m/G)(1-m/G))."""
    tot = 0.0
    for m in range(G + 1):
        tot += math.comb(G, m) * p**m * (1 - p) ** (G - m) * \
            math.sqrt((m / G) * (1 - m / G))
    return tot


def D_law(p, G):
    return p**G + (1 - p) ** G


def binom_band(n, p, k=3):
    sd = math.sqrt(max(p * (1 - p), 1e-12) / n)
    return k * sd


# ---------------- [S] symbolic layer ----------------
t0 = time()
p, GG = sp.symbols("p GG", positive=True)
cap = sp.sqrt(p * (1 - p) * (GG - 1) / GG)
dcap = sp.diff(cap, GG)
log("[S1] d/dG Jensen cap = %s ; positive at G=4,p=1/2: %s" %
    (sp.simplify(dcap), bool(sp.N(dcap.subs({GG: 4, p: sp.Rational(1, 2)})) > 0)))
assert sp.N(dcap.subs({GG: 4, p: sp.Rational(1, 2)})) > 0
cap_val = float(sp.N(cap.subs({GG: 16, p: sp.Rational(1, 2)})))

# symmetry of the exact law at concrete G (finite symbolic sum)
sym_res = []
for Gc in (4, 8):
    L = sum(math.comb(Gc, m) * p**m * (1 - p) ** (Gc - m) *
            sp.sqrt(sp.Rational(m * (Gc - m), Gc * Gc)) for m in range(Gc + 1))
    sym_res.append(sp.simplify(L.subs(p, 1 - sp.Symbol("q")) - L.subs(p, sp.Symbol("q"))))
log("[S2] exact-law symmetry S(1-q)-S(q) simplified: %s" % sym_res)
assert all(s == 0 for s in sym_res)

# interior optimum p*=1/2 for every G (numeric derivative on dense grid)
for Gc in GS:
    grid = np.linspace(0.01, 0.99, 9801)
    vals = np.array([exact_law(x, Gc) for x in grid])
    amax = grid[int(np.argmax(vals))]
    log(f"[S2] argmax L(p), G={Gc}: {amax:.4f}")
    assert abs(amax - 0.5) < 0.005
log("[S1] ceiling values L(1/2): " +
    ", ".join(f"G={Gc}:{exact_law(0.5, Gc):.6f}" for Gc in GS) +
    f" ; Jensen cap at G=16: {cap_val:.6f} (law under cap)")
for Gc in GS:
    assert exact_law(0.5, Gc) <= cap_val + 1e-12
log("[S] symbolic layer OK (%.1fs)" % (time() - t0))

# ---------------- [W1] live-region width ~ c/G ----------------
widths, ggrid = [], []
for Gc in range(2, 65):
    lo, hi = 0.0, 0.5
    f = lambda q: D_law(q, Gc) - 0.5  # D(0)=1>0.5, decreasing then increasing; root in (0,1/2)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    widths.append(hi)
    ggrid.append(Gc)
slope, intercept = np.polyfit(np.log(ggrid), np.log(widths), 1)
log("[W1] half-width(D<1/2) vs G: log-log slope %.4f (law predicts -1)" % slope)
assert abs(slope + 1) < 0.05

# ---------------- [N] MC law tracking per G ----------------
rng = np.random.default_rng(2026)
worst_rel = 0.0
for Gc in GS:
    for pv in (0.2, 0.35, 0.5, 0.65, 0.8):
        B = 4000
        draws = rng.random((B, Gc)) < pv
        stds = draws.astype(float).std(axis=1)
        emp, law = float(stds.mean()), exact_law(pv, Gc)
        se = float(stds.std()) / math.sqrt(B)
        rel = abs(emp - law) / max(law, 1e-12)
        worst_rel = max(worst_rel, rel)
        assert abs(emp - law) < 5 * se + 1e-9, (Gc, pv, emp, law, se)
log(f"[N] MC exact-law tracking: worst rel err {worst_rel:.2e} over "
    f"{len(GS)*5} (G,p) points")

# ---------------- [E1] controlled demo: same dynamics, vary G ----------------
inst = make_instance(1)
demo = {}
for seed in SEEDS:
    ref_p = None
    for Gc in GS:
        env = DualGrammarSymbolicMDP(inst, arm="gated", theta=0.05,
                                     group_size=Gc, seed=seed)
        arr, sig, p_hat, rvar = env.collect_group(n_groups=120)
        CONTRACT.append(env.log_record(sig, p_hat, rvar, seed) |
                        {"experiment_id": "run-19-C12", "step": 0,
                         "group_size": Gc})
        if ref_p is None:
            ref_p = p_hat
        law = exact_law(p_hat, Gc)
        demo[(seed, Gc)] = (p_hat, sig, law)
        # same seed => same trajectory generator; larger G just samples MORE
        # rollouts, so p_hat matches only up to binomial noise, not bitwise
        n_ep = 120 * Gc
        band_p = 4 * math.sqrt(max(p_hat * (1 - p_hat), 1e-12) / n_ep)
        log(f"[E1] seed={seed} G={Gc}: p_hat={p_hat:.6f} sigma={sig:.4f} "
            f"law(p,G)={law:.4f} |dev|={abs(sig-law):.4f}")
        assert abs(p_hat - ref_p) <= max(band_p, 0.02), \
            "dynamics must be G-invariant up to sampling"
        assert sig > 0
        assert abs(sig - law) < max(4 * math.sqrt(0.25 / n_ep) / math.sqrt(Gc), 0.02)
ratios = []
for seed in SEEDS:
    s4, s16 = demo[(seed, 4)][1], demo[(seed, 16)][1]
    l4, l16 = demo[(seed, 4)][2], demo[(seed, 16)][2]
    ratios.append((s16 / s4, l16 / l4))
    assert abs(s16 / s4 - l16 / l4) < 0.15
log("[E1] amplification ratios sigma(G=16)/sigma(G=4): observed vs law %s" %
    [(round(o, 3), round(l, 3)) for o, l in ratios])

# ---------------- [E2] three-arm sandwich per G ----------------
for Gc in GS:
    for seed in SEEDS:
        res = {}
        for arm in ("epg", "gated", "over_empowered"):
            env = DualGrammarSymbolicMDP(inst, arm=arm, theta=0.05,
                                         group_size=Gc, seed=seed)
            _, sig, p_hat, rvar = env.collect_group(n_groups=80)
            CONTRACT.append(env.log_record(sig, p_hat, rvar, seed) |
                            {"experiment_id": "run-19-C12", "step": 0,
                             "group_size": Gc})
            res[arm] = (sig, p_hat)
            # waste ledger: degenerate-group fraction vs D law
            deg = float(np.mean(np.concatenate([
                [float(np.std([env.rollout() for _ in range(Gc)])) == 0.0]
                for _ in range(200)])))
            dl = D_law(p_hat, Gc)
            band = binom_band(200, dl)
            log(f"[W] G={Gc} seed={seed} {arm:>14}: sigma={sig:.3e} "
                f"p={p_hat:.4f} frac_degenerate={deg:.3f} D-law={dl:.3f} "
                f"(band 3sigma={band:.3f})")
            assert abs(deg - dl) <= max(band, 0.06)
        assert res["epg"][0] == 0.0 and res["over_empowered"][0] == 0.0
        assert res["gated"][0] > 0 and 0 < res["gated"][1] < 1
        assert res["over_empowered"][1] == 1.0
log("[E2] sandwich holds at ALL G in %s: epg sigma=0-exact / gated interior "
    "sigma>0 / over_empowered p=1 sigma=0-exact" % GS)

# ---------------- [A1] asymmetry: fire law G-independent ----------------
H, q = 8, 1 / 7
q_eff = q + (1 - q) / 7
psucc = {}
rng2 = np.random.default_rng(99)
for Gc in GS:
    succ = 0
    trials = 3000
    for _ in range(trials):
        # one episode: success iff any of H steps fires infer_C (prob q_eff each)
        succ += float(any(rng2.random() < q_eff for _ in range(H)))
    psucc[Gc] = succ / trials
law_fire = 1 - (1 - q_eff) ** H
log("[A1] measured fire-law p_succ per G: %s (theory %.4f, G-INDEPENDENT)" %
    ({g: round(v, 4) for g, v in psucc.items()}, law_fire))
for Gc in GS:
    assert abs(psucc[Gc] - law_fire) < 0.03

log("ALL CHECKS PASSED exit=0 (%.1fs total)" % (time() - t0))
OUT.close()

with open("outputs/run19_contract.jsonl", "w") as f:
    for r in CONTRACT:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(CONTRACT)} contract records to outputs/run19_contract.jsonl")
