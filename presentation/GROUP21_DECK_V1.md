# Group 21 — integrated presentation V1 (16 Dec 2026)

Status: review draft for 19 Dec presentation. Twelve main slides, three backup slides, 12 minutes speaking + 3 minutes Q&A. All four members should review their assigned slides before final sign-off.

| Slide | Presenter | Title / evidence | Target seconds |
|---|---|---|---:|
| 1 | Yin Ruijun | Beyond CVaR: Risk-sensitive RL under market stress; title, original paper, motivation | 45 |
| 2 | Yin | Expected return vs lower-tail CVaR vs spectral risk; normalized weight density 1 / 5 / mixed 3 and .5 | 65 |
| 3 | Yin | Static objective, augmented state (X,S,C), alternating inner/outer optimization, theory limitations | 70 |
| 4 | Jiang Chengrui | Research gap: frozen policies under market distribution shifts | 50 |
| 5 | Jiang | OU exact transition; normal sigma 1, doubled volatility, Bernoulli .05 negative jump of -0.8613 | 70 |
| 6 | Jiang | Common mean-CVaR20 score; separate metrics, matched paths and 27 cells; distinguish absolute stress and deltas | 60 |
| 7 | Wang Zhenyu | Three state representations and shared 4x64 SiLU backbone, 21 actions x 50 quantiles | 60 |
| 8 | Wang | Reported 9 x 500k training runs, pinned upstream, engineering audit | 60 |
| 9 | Wang | Normal benchmark (use Yu's common snapshot for all main return values), separate inventory audit | 60 |
| 10 | Yu Qing | Mean and CVaR20 in three scenarios: high-vol mean gains coexist with tail deterioration | 60 |
| 11 | Yu (Jiang analysis) | Common score and strict cross-seed preference intervals; confirm handoff | 65 |
| 12 | Yu | Conditional conclusion and limitations | 55 |
| 13 | Jiang (backup) | Jump seed 1 inequality demonstration | Q&A |
| 14 | All (backup) | Full nine model-scenario summary table, CVaR5 and loss probability | Q&A |
| 15 | All (backup) | Paper, provenance and outstanding evidence | Q&A |

## Evidence and decisions

- Part 1 basis: paper-review/research/PART1_START_HERE.md (blob ae3aae4b1dc1c3d5dff9045ffe456823a4f92509). It is not merged into main yet; Yin should confirm wording.
- Parts 2–4 have merged into main. Source files: presentation/part2_v5_handoff.md, presentation/part3_wang.md, presentation/part4_yu.md, research/stress_preference_findings.md, research/FINAL_QA.md, report/part2_review_notes.md.
- Main results/part4_per_seed_summary.csv and research/data/part4_summary_snapshot.csv share blob 8c06c4f199ea07ae9003ce56b1f7612e0af6a3fe. The deck uses the ten-column projection of this snapshot; no mixture of Wang and Yu's normal reward versions. Inventory breach figures on slide 9 are explicitly from Wang's separate baseline audit.
- Corrected jump wording: SRM CVaR20 is better than DQN in jump, but worse than SRM's own normal baseline. No claim of universal superiority or full raw replay. The common score matches SRM training objective, so separate metrics and preference sensitivity are essential.
- Preference intervals normal (30.16%, 58.10%), high vol (24.22%, 57.42%), jump none. At lambda .5 SRM wins 3/3, 3/3, 2/3. These are descriptive comparisons of fixed policies, not confidence intervals.
- Original paper matching spectrum is WSCVaR3. Do not claim identical replication because upstream architecture differs from paper prose.
- The complete editable PPTX, 4-layout PPTX template, PDF preview and English speaking script are provided separately in the conversation. This file is the repository handoff, not the binary slides.
- Outstanding: check raw episode, freeze, matched-path and wrapper audit files; independent checkpoint replay; team sign-off; actual timed rehearsal. Do not close issues solely based on deck creation.

## Rehearsal

Each member has exactly 180 seconds allocated. Use backup only if asked; no need to read all text. Suggested handoffs: Yin -> Jiang (market-stress research gap), Jiang -> Wang (frozen policy implementation), Wang -> Yu (normal results to stress), Yu -> Q&A. Review version date 16 Dec; target team review 17 Dec and final rehearsal 18 Dec.