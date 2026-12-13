# Group 21 — Master execution guide
Paper: https://proceedings.mlr.press/v267/moghimi25a.html
Upstream: https://github.com/MehrdadMoghimi/QRSRM
Research: robustness of frozen risk-sensitive policies under market distribution shift. Proposed protocol, not completed results.
| Owner | Branch | Deliverables | Internal deadline |
|---|---|---|---|
| Yin Ruijun | paper-review | paper review, equations, limitations, slides 1–3, report theory | Dec 14 |
| Jiang Chengrui | financial-research | research design, protocol, metrics, slides 4–6, report methods, joint interpretation | Dec 14; interpretation Dec 17 |
| Wang Zhenyu | model-implementation | upstream SHA/license, environment, commands, checkpoints, logs, baseline results, slides 7–9 | setup Dec 13; training Dec 15 |
| Yu Qing | stress-testing | matched-path evaluation, raw CSV, summaries, figures, slides 10–12, report results | Dec 16–17 |
## Shared specification
Read [protocol v2](../financial-research/research/experiment_protocol_v2.md) via https://github.com/chengruij8-cmyk/MH6832-Group21-Research-Project/blob/financial-research/research/experiment_protocol_v2.md and [handoff](https://github.com/chengruij8-cmyk/MH6832-Group21-Research-Project/blob/financial-research/research/results_handoff.md). Confirm parameters together before final runs. Normal sigma=1, high sigma=2, jump sigma=1 with per-step p=.05 and magnitude 3 baseline innovation SD. QR-DQN, static QR-CVaR .2, QR-SRM .5 mean + .5 CVaR20. Train normal, freeze policy and auxiliary risk parameters, matched independent test paths. Target 3 seeds, 10000 episodes/cell, actual budgets recorded.
## Handoffs
Yin -> Jiang: verified paper claims and citations. Jiang -> Wang/Yu: protocol and metrics. Wang -> Yu: checkpoints, loader, configuration and baseline logs. Yu -> Jiang: raw matched rewards and figures. All -> Jiang: slides and report sections.
## Submission
Dec 18 integrate/rehearse; Dec 19 session 09:30–13:00 LT2, 15 min including Q&A (proposed 12+3). Dec 23 23:59 SGT report, official LaTeX template, max five pages excluding references. Each member reviews their own material. Use PRs to main; do not overwrite others' work. No fabricated results or unverified claims. Keep all issues open until reviewed.
