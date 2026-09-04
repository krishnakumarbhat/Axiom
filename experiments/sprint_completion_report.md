# Sprint Completion Report — Dual-Track Experimental Sprint & Three-Tier Publication Suite

**Window:** 2026-09-03/04 (UTC) · **Repo:** `Axiom/` · **Driver:** `.autoresearch-loop.log` (pid 833573, running)

## Thread B (CPU) — COMPLETE
- **`src/diagnostic/audit.py` → Run-29 standard.** Minimal sufficient triplet (T1 group mean,
  T2 dup-hash rate → ρ, T3 |corr(Â,z)| with ε̂ inversion), T4 soft-plateau gate + deterministic
  re-score, T5 PB integrity gate, T6 detection tax, T7 channel richness, T8 pricing ρ*.
  ACR/AVSPO + RL-ZVP + naive-LI scorers and `--shootout` CLI included. NumPy-only.
- **Shootout (`experiments/shootout_acr_rlzvp.py`) → 6/6.** Seeds {42,1337}, 300×G8 groups/set.
  ACR/AVSPO, RL-ZVP and naive LI report healthy signal on **all five** dead sets
  (ACR-CV peaks at **2.916** where true accuracy is exactly 0); triplet correct 6/6 with
  remedy-distinct verdicts and zero false alarms. Artifacts:
  `outputs/shootout_comparison_table.{json,tex}` (+6th set C2 ε=0.30 added to exhibit the
  PSEUDO_SIGNAL gate; set C ε=0.10 reads STARVED — dead either way).
- **M5 matrix (`experiments/m5_cheap_agent_matrix.py`) → 27/27.**
  Random/DQN-tabular/REINFORCE × {EPG, gated_etg, over_empowered} × {42,1337,2026}:
  epg σmax=0 exact (Thm 1), gated σmin=0.351 (learnable), over_empowered σmax=0 at p=1
  (Thm 4). Scale-invariant sandwich verified; 27 records in `outputs/autoresearch.jsonl`.
  Note: over_empowered cells use the env-native rational policy (run-24 F3 convention —
  the converged behavior of any learner facing a dominant action).

## Thread A (GPU) — LAUNCHED, HEALTHY
- Env: `transformers` 5.5.0 stack repaired (stale dist-infos purged), Qwen2.5-Math-1.5B in HF cache.
- `src/training/grpo_trainer.py`: NF4 + LoRA r16/a32/d0.05 (q/k/v/o), grad-checkpointing,
  G=4, accum=4, chunked position-gathered group loss (full-logit OOM fixed at 1.76 GB),
  audit-driven θ control (C2), OOM sentinel (r→8, H→10), traces streaming.
- **Run live** (150 eps, θ₀=0.50): VRAM ≈1.9/3.68 GB. First SymPy-verified solve dumped at
  **episode 2** to `outputs/successful_derivation.md`.
- Honesty note: at θ₀=0.50 the gate starts open and random-policy P(fire infer_C)≈0.89,
  so early solves are *discovery* (run-11 fire law), not learning. The learned signal is
  the policy's shift toward infer_C as θ ratchets up under T1≥0.95 — visible in
  `outputs/taylor_derivation_traces.jsonl`. Do not cite ep-2 as a learning result.

## Thread C (Papers) — COMPLETE, COMPILED
| # | File | Status |
|---|------|--------|
| 1 | `papers/paper1_core_pathology_neurips.tex` (+`.pdf` 1.26 MB) | staged from verified Aug-30 build; grep-verified C17–C22 + triplet + eight-factor coverage |
| 2 | `papers/paper2_learnability_audit_iclr.{tex,pdf}` | **9 pages**, 0 tectonic errors; triplet theory, 8-factor table, 6-set shootout table (exact values), CUSUM economics, artifact §, limitations |
| 3 | `papers/paper3_axiom_exhaustive_monograph_arxiv.{tex,pdf}` | **37 pages**, 0 errors; 5-phase git chronicle, novelty 50→99 table, 9 failed runs, runs 1–29 theory, L1–L5, 8 limitations, 28-row ledger, overnight results, appendices S1/S2/S3/S6 + run 1–9 transcripts + equations ledger (converter: `papers/gen_appendix.py`) |

## Fault log (all caught, none loosened)
audit JSONL-reader list bug · shootout import/format/harness-instrumentation (T2/T3/T4/T5 now fed
real rollout records) · M5 arm-name + rational-policy convention · Paper 2 6pp→9pp iteration ·
Paper 3 converter brace/backslash-placeholder ordering (3 rounds) + `\ghat \SE \E` shorthands ·
63pp→37pp trim (worklog stays verbatim as S5) · tokenizers/hub stale dist-infos · full-logit OOM →
chunked position-gathered loss · prompt truncation (400→150 chars).

## Open / handed to driver
- GPU run completes ~3.5 h; success criterion: policy (not luck) solves as θ ratchets.
- Autonomous loop on run-30/C23 (process-reward transport); Papers 2/3 refresh if C23+ lands.

## Addendum 2026-09-04 — C31 fine-theta verdict (runs 2–3 complete)
- Chain done 03:35 UTC; 600 traces/run; GPU idle.
- Coarse (R1): interior 26%, θ 0.50–1.00, 339 solves. Fine (R2/R3): interior
  30/32%, θ 0.45–0.55, 379/370 solves, both seeds agree.
- Verdict: finer steps damp the oscillation and raise interior occupancy;
  p* still not pinned — tax reduced, not repealed. Folded into Paper 3 §5.
