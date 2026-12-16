# Part 1 — Yin Ruijun | Slides 1–3

Editable V2 review draft. Target 180 seconds; revise your own slide text and speaking notes freely while preserving verified paper claims.

## Slide 1 — Beyond CVaR: Risk-sensitive RL under market stress (45 s)
On slide:
- Group 21: Yin Ruijun, Jiang Chengrui, Wang Zhenyu, Yu Qing.
- A frozen-policy extension of mean-reversion trading.
- Selected paper: Moghimi & Ku (2025), Beyond CVaR, ICML/PMLR 267.
- Design: 3 algorithms × 3 seeds × 3 scenarios.

Speaker notes:
Good morning. We are Group 21. Our selected ICML 2025 paper, Beyond CVaR by Moghimi and Ku, extends distributional reinforcement learning to more flexible static risk objectives. In trading, a high average reward can hide severe losses. We ask a related financial question: whether risk-sensitive policies trained in a normal market retain their advantages when market conditions change. I will introduce the paper’s risk measures and algorithm before we move to our research design.

## Slide 2 — From expected return to spectral risk (65 s)
On slide:
- QR-DQN: E[G]; all quantiles weighted equally (density 1).
- QR-CVaR: CVaR20(G); bottom 20% density 5, elsewhere 0.
- QR-SRM: 0.5 E[G] + 0.5 CVaR20(G); bottom 20% density 3, elsewhere .5.
- SRM is a normalized weighted quantile integral. Higher reward-based CVaR is better.

Speaker notes:
Expected reward weights all return quantiles equally. Lower-tail CVaR at twenty percent averages the worst fifth of outcomes, not just the twentieth percentile. It provides downside protection but gives no direct weight to better outcomes outside that tail. Spectral risk measures generalize both using a normalized, non-increasing quantile weight. Our three objectives are the mean, CVaR twenty, and an equal-weight combination of both. The combined spectrum places density three on the bottom fifth and one half elsewhere. This is a flexible compromise, rather than a universally optimal risk preference.

## Slide 3 — What QR-SRM contributes (70 s)
On slide:
- Static episode-level objective; augmented state (X,S,C).
- S_next = S + C r; C_next = gamma C.
- Outer: update auxiliary function h; inner: learn policy and return quantiles.
- Inner error bound and monotone outer lower bound, not general global optimality.
- Research gap: robustness to changed market dynamics is not established.

Speaker notes:
QR-SRM evaluates the distribution of total discounted episode reward, rather than repeatedly applying the same risk measure at each step. It augments the state with past discounted rewards and the current discount factor. The algorithm alternates between updating an auxiliary risk function and learning the policy and return quantiles. The paper establishes inner error bounds and a monotone outer lower bound under its assumptions, not global optimality for every spectral objective. Its original trading experiment uses fixed market dynamics, so it motivates our extension to market stress. Jiang will now explain our research design.

## Your editable space
- Replace the introductory example or risk-spectrum explanation if you prefer.
- Condense the algorithm explanation; add the intermediate-risk interpretation only if it fits the time.
- Keep the paper citation and theoretical limits; hand off to Jiang's market-stress question.
- Review notes: [ ] owner checked [ ] wording aligned [ ] timed rehearsal.

Sources: [paper](https://proceedings.mlr.press/v267/moghimi25a.html), sections 3–5 and 6.2; [Yin's theory branch](https://github.com/chengruij8-cmyk/MH6832-Group21-Research-Project/blob/paper-review/research/PART1_START_HERE.md).
