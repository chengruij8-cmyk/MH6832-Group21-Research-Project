# Group 21 research plan

## Proposed extension
Evaluate robustness of spectral risk-sensitive distributional RL under market stress in mean-reversion trading. Compare QR-DQN, QR-CVaR and QR-SRM on common held-out paths. Train in normal conditions; test normal, doubled volatility and negative jump scenarios without retraining. Parameters are provisional pending source-code review.

## Questions
1. How do objectives affect mean and lower-tail returns?
2. How does out-of-distribution stress change performance?
3. Does a mean-CVaR mixture offer a useful trade-off?

## Acceptance criteria
Document original contributions and limitations, our extension, reproducible results and explanation. No fabricated results. Report negative findings and uncertainty.

Paper: https://proceedings.mlr.press/v267/moghimi25a.html
Upstream: https://github.com/MehrdadMoghimi/QRSRM
