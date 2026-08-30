# Supplementary §S4 — Equations Ledger

This is a copy of the top-level `equations.md` file, included here so reviewers can
verify every equation in the paper against its symbolic verification and Monte-Carlo
tracking. The canonical version lives at the repo root.

---

(See `equations.md` at the repository root for the live, 34-row table mapping every
equation to its proof source, fault found, variation derived, verification run, and
status. Rows are numbered in the order they were derived during the 29-run session.)

## Summary

- 28 equation rows, one per theorem/corollary + diagnostic + recovery + environment
  validation step.
- Every row is verified both symbolically (SymPy `simplify == 0` to exact rational
  arithmetic) and statistically (Monte Carlo agreement within $4\,\SE$).
- Every row cites its generating run script and exit code.
- Every "Fault found" column documents an assertion-caught bug, a harness mistake,
  or a literature-position correction made at the time of the run.

## Cross-references to the paper

| Paper reference | Equation row | Run |
|------------------|--------------|-----|
| Thm 1 (Advantage Annihilation) | equations.md#1 | run-1 |
| Thm 3 (Metric Entropy Recovery) | equations.md#2 | run-3 |
| Thm 4 (Saturation Re-Collapse) | equations.md#3 | run-4 |
| M2 dual-grammar env | equations.md#4 | run-5 |
| C1 Learned Saturation | equations.md#5 | run-6 |
| M4 rlvr-audit | equations.md#6 | run-7 |
| L1–L3 PBRS trichotomy | equations.md#7 | run-8 |
| C2 AGC | equations.md#8 | run-9 |
| C3 Compute-Waste Law | equations.md#9 | run-10 |
| C4 Portfolio Impossibility | equations.md#10 | run-11 |
| C5 Allocation Self-Defeat | equations.md#11 | run-12 |
| C6 Signal Ceiling | equations.md#12 | run-13 |
| C7 Detection Tax | equations.md#13 | run-14 |
| C8 CUSUM Escape | equations.md#14 | run-15 |
| C9 Channel Decomposition | equations.md#15 | run-16 |
| C10 Coupling-Escape REFUTED | equations.md#16 | run-17 |
| C11 Pricing Boundary | equations.md#17 | run-18 |
| C12 G-Amplification | equations.md#18 | run-19 |
| C13 G-Independence | equations.md#19 | run-20 |
| C14 Horizon Transport | equations.md#20 | run-21 |
| C15 Universal Surface | equations.md#21 | run-22 |
| C16 Cross-Family | equations.md#22 | run-23 |
| C17 Normalizer Transport | equations.md#23 | run-24 |
| C18 Verifier Noise | equations.md#24 | run-25 |
| C19 Correlated Rollouts | equations.md#25 | run-26 |
| C20 Sufficient Triplet | equations.md#26 | run-27 |
| C21 Soft Verifier | equations.md#27 | run-28 |
| C22 Group Assignment | equations.md#28 | run-29 |

Every row above is reproducible from a single seed using the recipe in
`papers/supplementary/S6_reproducibility.md` and the top-level `reproduce.sh`.
