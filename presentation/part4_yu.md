# Presentation — Yu Qing: Slides 10–12

## Slide 10 — Out-of-Sample Stress-Test Results

**Title:** Slide 10 — Out-of-Sample Stress Testing: 27 Frozen-Policy Cells

**Headline:** Stress changes both return and ranking: QR-DQN and QR-SRM increase mean under high volatility, while QR-CVaR remains more tail stable.

### Evaluation design

- Three policies: QR-DQN, QR-CVaR (CVaR 20%), and QR-SRM (50% CVaR 20% + 50% mean)
- Three training seeds: 1, 2, 3
- Three market scenarios: normal ($\sigma=1$), high volatility ($\sigma=2$), and negative jumps ($p=0.05$, jump size $-3\eta_0=-0.8613$ per 10% step)
- 10,000 episodes per cell; 27 cells; 270,000 episode observations
- Matched episode IDs 0–9999 across policies and scenarios. The normal, high-volatility and jump paths are generated with the shared Gaussian and jump streams documented in `results/part4_matched_path_audit.csv`.

### Across-seed mean and CVaR20 comparison

| Model   | Scenario |        Mean $G$ |      CVaR20($G$) |       CVaR5($G$) | Loss probability |              SD |
| ------- | -------- | --------------: | ---------------: | ---------------: | ---------------: | --------------: |
| QR-DQN  | Normal   | 1.5772 ± 0.0230 | -1.4031 ± 0.1022 | -3.3270 ± 0.2999 |  0.1881 ± 0.0029 | 2.0279 ± 0.0811 |
| QR-DQN  | High vol | 3.2807 ± 0.0495 | -3.3620 ± 0.1401 | -7.5643 ± 0.5912 |  0.2028 ± 0.0014 | 4.4599 ± 0.1301 |
| QR-DQN  | Jump     | 1.9799 ± 0.1964 | -1.5408 ± 0.2437 | -3.7836 ± 0.3430 |  0.1824 ± 0.0179 | 2.4932 ± 0.0377 |
| QR-CVaR | Normal   | 0.7210 ± 0.0922 | -0.3279 ± 0.0702 | -1.5173 ± 0.2081 |  0.1030 ± 0.0065 | 0.7320 ± 0.1010 |
| QR-CVaR | High vol | 0.9695 ± 0.0946 | -1.2001 ± 0.5244 | -4.3733 ± 1.5168 |  0.1208 ± 0.0170 | 1.8335 ± 0.4888 |
| QR-CVaR | Jump     | 0.8185 ± 0.1230 | -0.2870 ± 0.0159 | -1.5919 ± 0.1099 |  0.0937 ± 0.0020 | 0.7962 ± 0.0649 |
| QR-SRM  | Normal   | 1.3548 ± 0.0302 | -0.7487 ± 0.0488 | -2.3261 ± 0.0676 |  0.1399 ± 0.0112 | 1.4786 ± 0.0368 |
| QR-SRM  | High vol | 3.1011 ± 0.1381 | -2.2891 ± 0.0757 | -6.0160 ± 0.2693 |  0.1653 ± 0.0060 | 3.7050 ± 0.1740 |
| QR-SRM  | Jump     | 1.7033 ± 0.1463 | -0.8444 ± 0.3049 | -2.6987 ± 0.4134 |  0.1369 ± 0.0275 | 1.8825 ± 0.0920 |

### Key comparison

- **High volatility:** Mean values rise to 3.2807 for QR-DQN and 3.1011 for QR-SRM, but CVaR20 declines sharply to -3.3620 and -2.2891, respectively.
- **Negative jumps:** QR-CVaR preserves the lowest loss probability, 0.0937, and a CVaR20 of -0.2870. QR-SRM improves its CVaR20 to -0.8444 while retaining a mean of 1.7033.
- The table should not be read as a universal ranking. Mean and lower-tail risk move differently in high-volatility and jump environments.

**Figure:** `results/part4_mean_cvar20_by_scenario.png`

**Source tables:** `results/part4_across_seed_summary.csv`, `results/part4_per_seed_summary.csv`

**Speaker notes (English):**

> This slide presents the main out-of-sample results for Part 4. We evaluated nine frozen checkpoints—three algorithms, three training seeds—under normal volatility, doubled volatility, and negative jumps. Each of the 27 cells contains 10,000 episodes, giving 270,000 observations in total.
>
> Importantly, episode ID is a shared experimental key. The same ID uses the same base Gaussian and jump stream across models and scenarios. This matched-path design prevents differences in random sequences from being mistaken for differences in policy behavior.
>
> Looking first at high volatility, the mean return of QR-DQN rises to 3.2807 and QR-SRM rises to 3.1011. However, their CVaR20 values fall to negative 3.3620 and negative 2.2891. Therefore, higher average profit does not mean safer performance.
>
> Under jumps, QR-CVaR has the lowest loss probability at 0.0937 and the least negative CVaR20 at negative 0.2870. QR-SRM remains in the middle, with mean 1.7033 and CVaR20 negative 0.8444. These are across-training-seed means with seed standard deviations shown in the table and figure.

---

## Slide 11 — Risk-Return Trade-off and Distributional Change

**Title:** Slide 11 — Mean–CVaR Trade-off and Return Distributions

### Matched stress-minus-normal changes

| Model   | Stress            | ΔMean ± across-seed SD | ΔCVaR20 ± across-seed SD | ΔCVaR5 ± across-seed SD | ΔLoss probability ± SD |
| ------- | ----------------- | ---------------------: | -----------------------: | ----------------------: | ---------------------: |
| QR-DQN  | High vol − normal |       +1.7036 ± 0.0281 |         -1.9589 ± 0.0486 |        -4.2374 ± 0.3052 |       +0.0147 ± 0.0037 |
| QR-DQN  | Jump − normal     |       +0.4027 ± 0.1754 |         -0.1377 ± 0.3306 |        -0.4566 ± 0.6187 |       -0.0057 ± 0.0189 |
| QR-CVaR | High vol − normal |       +0.2485 ± 0.0478 |         -0.8723 ± 0.5017 |        -2.8560 ± 1.4113 |       +0.0178 ± 0.0182 |
| QR-CVaR | Jump − normal     |       +0.0974 ± 0.0320 |         +0.0409 ± 0.0820 |        -0.0746 ± 0.1822 |       -0.0093 ± 0.0085 |
| QR-SRM  | High vol − normal |       +1.7464 ± 0.1079 |         -1.5404 ± 0.1063 |        -3.6900 ± 0.2543 |       +0.0254 ± 0.0065 |
| QR-SRM  | Jump − normal     |       +0.3485 ± 0.1351 |         -0.0958 ± 0.2581 |        -0.3726 ± 0.4594 |       -0.0030 ± 0.0164 |

### Interpretation

- QR-CVaR's static tail objective produces the narrowest normal and jump distributions and lowest loss probability, but its mean remains 0.7210 under normal and 0.8185 under jumps.
- QR-DQN delivers the largest mean in every scenario, but also the largest CVaR20 and CVaR5 deterioration under high volatility.
- QR-SRM sits between these endpoints: mean 1.7033 under jumps, CVaR20 -0.8444, and loss probability 0.1369.
- The increase in mean under high volatility is mainly accompanied by substantially increased SD: from 2.0279 to 4.4599 for QR-DQN and from 1.4786 to 3.7050 for QR-SRM.

**Figures:**

- `results/part4_mean_cvar20_by_scenario.png`
- `results/part4_return_distributions.png`
- `results/part4_stress_minus_normal_mean.png`

**Source table:** `results/part4_stress_minus_normal.csv`

**Speaker notes (English):**

> Slide 11 separates two effects that can be confused: an increase in mean and a deterioration in downside risk.
>
> The stress-minus-normal table shows that high volatility raises mean for all three policies. QR-SRM has the largest mean increase at 1.7464, QR-DQN has 1.7036, and QR-CVaR has only 0.2485. But the CVaR20 changes are negative for all policies: negative 1.9589 for QR-DQN, negative 1.5404 for QR-SRM, and negative 0.8723 for QR-CVaR.
>
> This pattern is visible in the return distributions. High volatility spreads the distributions and creates more extreme losses, while the jump case creates its own long downside tail. QR-CVaR maintains a concentrated distribution, especially in normal and jump scenarios.
>
> The trade-off is therefore not uniform. QR-DQN maximizes mean but has the weakest tail outcome under high volatility. QR-CVaR preserves downside stability, but is highly conservative and sacrifices return. QR-SRM provides a middle balance, though it does not dominate in every metric.

---

## Slide 12 — Findings, Negative Results and Limitations

**Title:** Slide 12 — What We Can and Cannot Conclude

### Core findings

1. **The matched-path test does not identify a single universal winner.** Rankings depend on the objective and stress scenario.
2. **QR-SRM is not uniformly best in stress.** It has the strongest high-volatility mean improvement and a competitive common score, but QR-DQN still has the highest high-volatility mean and QR-CVaR has the strongest tail stability.
3. **Static QR-CVaR is conservative.** In normal conditions it produces Mean 0.7210 and CVaR20 -0.3279. Under high volatility, CVaR20 deteriorates to -1.2001 and CVaR5 to -4.3733, while under jumps it retains the lowest loss probability, 0.0937.
4. **Jump risk is not reflected by mean-only success.** QR-DQN's jump mean is 1.9799, but its CVaR20 is -1.5408 and loss probability remains 18.24%. QR-SRM improves the jump CVaR20 to -0.8444 and lowers loss probability to 13.69%.

### Negative and incomplete results

- QR-DQN and QR-SRM show large high-volatility mean gains, but these gains are paired with CVaR20 and CVaR5 degradation.
- The normal model of QR-CVaR underperforms in mean, illustrating a possible over-conservative policy under the common price simulator.
- Jump results are less severe in CVaR20 than high volatility for all policies, so a negative jump $p=0.05$ should not be described as the worst stress case by itself.
- We did not run a live market or transaction-cost-adaptive stress test. Therefore, the result measures performance in the specified synthetic environment rather than realized trading profitability.

### Limitations

- Training is normal-regime-only; policies are frozen and not retrained or tuned on stress paths.
- Only 3 independent training seeds are used, so across-seed uncertainty is limited.
- The environment uses one mean-reverting OU process, discrete actions, and fixed horizon/cost parameters.
- Inventory may exceed the declared observation bound because the upstream `TradingEnv-v0` does not clip inventory; inventory violations are reported separately rather than hidden.
- Across-seed SD is used for uncertainty, not episode-level variability.
- Drawdown is not reported because the simulator does not provide a consistent positive wealth process.

**Figures:**

- `results/part4_return_distributions.png`
- `results/part4_stress_minus_normal_mean.png`
- `results/part4_mean_cvar20_by_scenario.png`

**Audit evidence:**

- `results/part4_freeze_audit.csv`
- `results/part4_matched_path_audit.csv`
- `results/part4_wrapper_equivalence_audit.csv`
- `results/part4_raw_episode.csv`

**Speaker notes (English):**

> Our central finding is that stress testing exposes a trade-off rather than a simple ranking of the three policies.
>
> QR-CVaR is the conservative policy. It has the lowest normal and jump mean among the three, which is a negative result if mean return is the primary objective. Yet it also has the lowest jump loss probability at 0.0937 and a CVaR20 that remains close to zero in jumps.
>
> QR-SRM is a compromise. It improves on QR-CVaR in mean and on QR-DQN in tail risk for several comparisons, but it does not dominate every metric. QR-DQN has the highest mean, especially in high volatility, but does so with substantially larger tail and distribution dispersion.
>
> We should be careful with the high-volatility mean increases. They occur with much larger standard deviations and worse CVaR20 and CVaR5, so mean improvement is not evidence of robustness.
>
> Finally, this is a synthetic out-of-sample study. Policies were frozen, so there was no retraining or test-time tuning. The result depends on the OU process, fixed costs, discrete actions, and 10-step horizon. Only three training seeds are available, and inventory violations and the lack of a consistent wealth process remain important limitations.
