# Axiom — Archive

This directory holds deprecated or pre-Track-B material. The paper and the Track-B deck
do **not** depend on anything here. Kept for context.

| File | What it is | Why archived |
|------|------------|--------------|
| `presentation_v1.html` | The original 11-slide deck covering only the 9 failed SFT/RL runs. | Superseded by `presentation_v3.html` (Track B). |
| `presentation_v2.html` | The 18-slide second deck, 7 acts, mixing the failure story with the theory chain. | Superseded by `presentation_v3.html`. |
| `autoresearch_initial_spec.md` | The original 5-phase plan (SFT+RL on the Taylor sheet) that drove runs 1–9. | The pivot at run 10 reconfigured the loop to study the failure itself. |

The canonical Track-B deck is `../presentation_v3.html` (20 slides, includes
"What Failed / What I Got" split-screen, 5 named refutations, limitations slide).
The canonical paper is `../papers/invariant-metric-pathology-neurips-2026.{tex,pdf}`.

Nothing in this directory is referenced by the paper's reproducibility recipe
(`../reproduce.sh`).
