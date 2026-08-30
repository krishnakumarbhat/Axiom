# Supplementary §S3 — Limitations Ledger

This document tabulates the seven honest gaps in the paper, each with its worklog line
number and a reproduction pointer. Every gap is acknowledged in `paper.tex §8` (Limitations).

| # | Gap | Worklog line | Reproduction pointer |
|---|-----|--------------|----------------------|
| 1 | Determinism and trajectory-independence | paper.tex §8 | n/a (closed-form limit) |
| 2 | Window-optimality kernel calibration (C7) | worklog line 147–148 | `experiments/run-14_detection_tax.py` |
| 3 | T3 requires recordable covariates (C20) | worklog line 281 | `experiments/run-27_audit_completeness.py` |
| 4 | Finer-horizon ablation (C14) | worklog line 215 | `experiments/run-21_horizon_transport.py` |
| 5 | Degraded novelty sweeps (C18–C21) | worklog lines 269, 279, 290 | n/a (sweep is a literature check, not a result) |
| 6 | LLM-scale row is preliminary | autoresearch_research.md line 73 | `experiments/run-6_m5_learned_saturation.py` (cheap-agent) |
| 7 | Reward support scope (C21) | strategies.md row 33 | `experiments/run-28_soft_verifier_transport.py` |
| 8 | Environment scope | paper.tex §8 | n/a (out of scope for the audit) |

## Gap 1 — Determinism and trajectory independence

**Closed-form scope.** The exact finite-$G$ energy law (Lemma 1) and its support-generality
extension (Theorem 2) are derived under the assumption of a deterministic environment and
(where stated) score–trajectory independence. The horizon transport (C14) covers the
correlated case but closed forms degrade to bounds. The energy law concerns the
normalized-advantage head's second moment, not full optimization dynamics: no global
convergence claims under off-policy drift are made.

**Why this is a gap, not a bug.** The whole point of the exact-law framework is that it
admits closed forms *only* in the deterministic limit. Relaxing the limit costs the
closed form. The honest claim is: the deterministic limit is a real and important case
(production RLVR is largely deterministic in the verifier step), and within that limit
the laws are exact.

**Mitigation.** A practitioner whose environment is non-deterministic should (a) verify
the score–trajectory independence assumption empirically on their setup, and (b) use the
audit triplet (C20) to detect violations.

## Gap 2 — Window-optimality kernel calibration (C7)

**The number.** The idealized design law $W^* \approx 19$ lands in the flat-optimal
region of the empirical curve but does not pin the empirical argmin ($W = 10$). The
discrepancy is ~2× and is robust across the two seeds {42, 1337}.

**Why.** True noise decay is two-timescale (adaptation-limited), misfitting any single
kernel. The idealized law assumes binomial-tail decay with a single timescale; the
empirical decay has an additional slow mode from the tabular Q-learner's adaptation
rate.

**Mitigation.** Larger replication budget. Exact $\lambda(W)$ from binomial tails with
adaptation correction. Open work; flagged in the paper.

**What the paper still claims.** C7's qualitative structure is unaffected: the optimal
window slides off the small-W edge, terminating at the $W=1$ causality floor by $G=16$.
The quantitative kernel calibration is the open piece.

## Gap 3 — T3 requires recordable covariates (C20)

**The number.** The sufficient audit triplet's third statistic, $|\mathrm{corr}(\hat A_i, z_i)|$,
presumes recordable rollout-level policy covariates. In our environment, $z_i$ is the
fired-action indicator. In production LLM API deployments, rollouts may be opaque
(no per-step action visibility), and T3 cannot be computed.

**What the paper still claims.** The triplet is **minimal, not omnipotent.** Where T3
is computable (instrumented envs, on-prem training), the triplet separates
HEALTHY/PSEUDO/DEPENDENCE/STARVED/SATURATED 16/16 PERFECTLY on both seeds. Where T3 is
not computable (opaque rollouts), C18's observational-equivalence impossibility is
tight and no audit separates label noise from interior difficulty.

**Mitigation.** Use a black-box variant of the audit (T1 + T2 only) to detect the
VERIFIER-NOISE and WITHIN-GROUP-DEPENDENCE regimes (both of which C18/C19 show are
*visible to T1+T2* via the attenuation identity and the dup-collision rate). For
PSEUDO-SIGNAL detection specifically, instrument your environment if you can.

## Gap 4 — Finer-horizon ablation (C14)

**The number.** Horizon transport is verified on $H \in \{2, 4, 8, 16, 32\}$, a 5-point
grid. The non-monotone discovery-tax finding (interior worst-horizon band, floor $1/q$)
needs replication at finer $H$ resolution to be definitive.

**Why.** The grid is the one used for the law-tracking test. The non-monotonicity claim
rests on the symbolic sign of $dS/dH$ taking both signs; the empirical demonstration
matches the symbolic claim, but a finer grid would tighten the interior-band location.

**Mitigation.** A 12-point grid ($H \in \{2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32\}$)
would be a one-day experiment. Marked as open work.

## Gap 5 — Degraded novelty sweeps (C18–C21)

**The disclosure.** Novelty sweeps for runs 25–28 degraded: arXiv export API rate-limited
(HTTP 429), DDG captcha-walled, Bing returned dictionary noise. C18–C21 novelty was held
at 99 rather than incremented. This is disclosed in `autoresearch_research.jsonl` and the
dashboard.

**Why this does not weaken the theorems.** The novelty score is a literature-position
metric, not a result-validity metric. Every C18–C21 theorem is verified symbolically
($\mathrm{sp.simplify} \equiv 0$) and by Monte Carlo (within $4\,\SE$) independently of
the novelty-sweep outcome. The sweep is a check that the result is *new*; the
verification is a check that the result is *true*.

**What is logged.** Each of the four degraded runs has a `degraded_sweep_disclosed: true`
field in the JSONL log. Reviewers can grep for it.

## Gap 6 — LLM-scale row is preliminary

**The number.** All structural claims are verified on cheap-agent rows: random, tabular
Q, DQN AST-MLP, small transformer. The Qwen2.5-Math-1.5B QLoRA row on consumer 4 GB
hardware is a single configuration.

**Why this is enough for the structural claims.** The collapse theorem (Thm 1) is
parameter-free: it does not depend on the function approximator. The energy law
(Lemma 1) is a closed-form expectation over groups; it does not depend on the
optimization method. The eight-factor corollary is a structural accounting, not an
empirical claim about LLM-scale training.

**Why this is not enough for the empirical recovery demonstration.** The C1–C22
empirical results are demonstrated on tabular Q, where the agent's behavior is
fully observable. The QLoRA LLM row is the natural next step but is not in this paper.

**Mitigation.** The LLM-row is the headline of the future-work section.

## Gap 7 — Reward support scope (C21)

**The number.** Soft-verifier transport (C21) covers atom-free continuous distributions
(uniform jitter, Beta, mixtures). Discrete multi-level support (e.g. a 5-point Likert
scale) is an open transport case. Order-statistic forms of T3 are also untested.

**Why.** The closed form in C21 uses the exchangeable-moment identity
$\E[(s_i - \bar s)^2] = (\nu_2 - \mu^2)(G-1)/G$, which holds for any score family with
finite second moment. The atom-free assumption enters via the absence of the
endpoint-cliff phenomenon, which depends on the support being continuous.

**Mitigation.** A discrete-support extension is a two-day experiment. The framework
admits it; the symbolic transport changes; we have not run it.

## Gap 8 — Environment scope

**The number.** The audit suite is verified on symbolic derivation with exact SymPy
verification. Extending it to fuzzy domains (code execution with hidden tests,
LLM-as-judge scoring) is future work.

**Why.** The audit's correctness depends on the verifier being well-defined. Code
execution verifiers have non-deterministic outcomes (timeouts, network errors) and
LLM judges have non-constant bias. The C21 (soft verifier) extension is the natural
stepping stone; C18 (noisy verifier) is the relevant theorem.

**Mitigation.** C18's observational-equivalence result is *the* warning: a fuzzy-domain
RLVR pipeline can manufacture pseudo-signal invisibly. Future work should
(a) extend the audit to support continuous and discrete fuzzy verifiers per C21,
(b) use the C18 flip-channel analysis to detect noise masquerade, and
(c) instrument the env to compute T3 wherever possible.

## What these gaps imply for the paper's practical directive

The practical directive is unchanged: **audit before you train.** The gaps are
about the *quantitative* reach of the theorems (kernel calibration, finer grid,
discrete support) and the *empirical* reach (LLM scale, fuzzy domains), not about
the *qualitative* structure. The collapse theorem, the recovery theorem, and the
eight-factor corollary stand.
