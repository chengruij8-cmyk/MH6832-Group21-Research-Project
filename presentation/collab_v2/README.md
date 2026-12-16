# Group 21 — collaborative presentation V2 (16 December 2026)

Review-ready, not yet team-approved. Presentation: 19 December; 12 minutes speaking + 3 minutes Q&A. Twelve main slides, three backup slides.

## Edit only your assigned segment

| Presenter | Slides | Editable slide content + speaker notes | Target |
|---|---|---|---|
| Yin Ruijun | 1–3 | [Part 1](part1_yin.md) | 180 s |
| Jiang Chengrui | 4–6 | [Part 2](part2_jiang.md) | 180 s |
| Wang Zhenyu | 7–9 | [Part 3](part3_wang.md) | 180 s |
| Yu Qing | 10–12 | [Part 4](part4_yu.md) | 180 s |
| All | 13–15 | [Q&A and evidence](backup_qa.md) | Not included in main talk |

All four members have repository write or admin access as checked on 16 December. The files are separate to reduce editing collisions, not permission-restricted. Each presenter may freely refine their own wording, diagrams, examples and arrangement. Each file contains a short on-slide draft, English speaking notes and optional edit suggestions. Keep three main slides and approximately 3 minutes per person. Confirm shared results and cross-part changes with the team.

## PowerPoint workflow

The V2 editable master, four individual three-slide PPTX files, backup slides and optional layouts are supplied in the conversation's collaboration package. The PPTX binaries are not stored in GitHub in this commit. Use the individual PPTX corresponding to your assigned slides, or edit your Markdown source directly via the GitHub pencil. The master has native text/shapes, three editable data charts on slides 10–11 and editable tables on 7, 9, 14. To edit chart values use PowerPoint Edit Data; do not change reported figures without checking source. Save as PartX_Name_v2_reviewed.pptx, send to the coordinator; merge by replacing the matching slides with source formatting and preserve original page numbers. Keep backup/optional layouts outside the 12-slide main talk. Update your Markdown script to match your slide edits; do not maintain duplicate competing scripts.

## Shared design and evidence (do not silently change)

- 16:9; navy #142B43, teal #087F77, blue #3C6E9F, amber #B4772C; Aptos or compatible sans-serif. One message per slide, readable labels, source footer.
- Primary data: main/results/part4_per_seed_summary.csv and research/data/part4_summary_snapshot.csv share blob 8c06c4f199ea07ae9003ce56b1f7612e0af6a3fe. Use Yu's normal baseline consistently for all stress comparisons. Wang's inventory audit is a separate source.
- Lower-tail reward CVaR: higher is better. Mean is discounted cumulative reward, not a percentage investment return. High volatility increases mean but worsens tail metrics. SRM leads average 50/50 common score in all scenarios, but QR-CVaR leads absolute CVaR20.
- At lambda=.5 SRM wins 3/3, 3/3 and 2/3 seeds; strict all-seed intervals normal (30.16%,58.10%), high vol (24.22%,57.42%), jump none. These are fixed-policy descriptive comparisons, not confidence intervals or retraining.
- Negative jump probability .05 per step, shock -0.8613; shifts conditional mean. Do not say SRM's jump CVaR improved versus its own normal.
- Use the matching WSCVaR3 paper spectrum. This is an extension of public code, not identical replication or proof of universal superiority. Raw episode/checkpoint replay and missing audit files remain outstanding independently.

## Review and sign-off

- [ ] Yin: review slides 1–3 and source references.
- [ ] Jiang: review slides 4–6 and backup 13; cross-check preference analysis with Yu.
- [ ] Wang: review slides 7–9, confirm checkpoints and configuration.
- [ ] Yu: review slides 10–12 and data provenance.
- [ ] Coordinator: collect four revised parts, preserve 12 main slides, review consistency and export PDF.
- [ ] All: complete timed rehearsal (12 minutes) and reserve 3 minutes for Q&A.

No automatic sign-off or issue closure. Proposed review by 17 December, rehearsal 18 December, presentation 19 December. Final report separately due 23 December.

Original V1 history: [GROUP21_DECK_V1.md](../GROUP21_DECK_V1.md).
