# Part 4 — Out-of-Sample Stress Testing

## 4.1 Purpose and Experimental Scope

Part 4 evaluates whether policies trained only on the normal mean-reverting price environment remain effective when the test environment moves outside the training regime. The study freezes nine 500k-step checkpoints: QR-DQN, QR-CVaR with CVaR$_{0.20}$, and QR-SRM with 50% CVaR$_{0.20}$ plus 50% mean, each with training seeds 1, 2 and 3.

The research question is whether tail-sensitive policies—QR-CVaR and QR-SRM—preserve downside performance under volatility or jump shocks better than the risk-neutral QR-DQN policy. The protocol does not permit retraining, test-time tuning or adaptive selection of policy parameters. The checkpoint and auxiliary-state values therefore remain fixed throughout evaluation.

The main delivery includes 270,000 episode outcomes across 27 policy/seed/scenario cells:

- 3 algorithms × 3 training seeds × 3 primary scenarios;
- 10,000 episode IDs per cell, with IDs 0–9999;
- normal: $\sigma=1$;
- high volatility: $\sigma=2$;
- negative jumps: $\sigma=1$, Bernoulli jump probability $p=0.05$ per step, and magnitude $-3\eta_0=-0.861266$.

The empirical per-cell sample size is complete. `results/part4_raw_episode.csv` contains 270,000 data rows and the strict header

```text
model,train_seed,scenario,episode_id,discounted_reward
```

It contains no NaN, infinity or duplicate `(model, train_seed, scenario, episode_id)` key.

## 4.2 Protocol and Matched-Path Design

### 4.2.1 Frozen checkpoints

All nine checkpoints completed 500k environment steps. QR-DQN requires only the network weights. QR-CVaR additionally requires the final static outer threshold $b_0$, and QR-SRM additionally requires the final $\theta_0$ state and the reconstructed spectrum weights $\mu$. These auxiliary states are frozen rather than updated during evaluation.

Evidence for the checkpoint inventory is recorded in `results/part4_freeze_audit.csv`:

- 9 completed main runs;
- 9 model files;
- 3 QR-CVaR auxiliary-state files;
- 3 QR-SRM auxiliary-state files;
- each training seed reported a single `*.cleanrl_model` checkpoint.

### 4.2.2 Common random numbers and matched episode IDs

The evaluation pre-generates shared Gaussian innovations $Z$ and independent jump uniforms $U$ with the evaluation seed 42. The random streams are independent, because Gaussian innovations and Bernoulli jump draws are not generated from the same call sequence. The same episode ID uses the same innovations and jump uniforms across:

1. every model;
2. every training seed;
3. normal, high-volatility and jump scenarios.

Consequently, differences in a return for a given episode ID reflect policy behavior and scenario transformation, not a different random price path. The path-level audit is provided in `results/part4_matched_path_audit.csv` and `results/part4_crn_paths_audit.csv`.

The normal price-path SHA-256 and all scenario hashes are retained in `results/part4_matched_path_audit.csv` and `results/part4_crn_paths_audit.csv`; these hashes are audit identifiers, not independently interpreted performance results.

### 4.2.3 Wrapper and inventory equivalence

For 200 episodes in each model/seed/scenario cell, the vectorized implementation was compared with the unmodified upstream environment and wrapper step. The maximum absolute difference in cumulative discounted reward was between $1.11\times10^{-15}$ and $7.11\times10^{-15}$. This is machine-level agreement rather than substantial policy divergence. Details are in `results/part4_wrapper_equivalence_audit.csv`.

The simulator's inventory dynamics were preserved without clipping. The original TradingEnv-v0 observation declares $|q_t|\leq5$, but `step()` adds the action directly to inventory. Inventory violations are therefore treated as a separate audit quantity, not as a silent modification to environment dynamics.

## 4.3 Risk-Metric Construction

For each episode, the primary outcome is cumulative discounted reward

$$
G=\sum_{t=0}^{T-1}\gamma^t r_t,
$$

with $\gamma=0.99$. Undiscounted P&L is not substituted for $G$. The primary and secondary metrics are:

- Mean return: $\mathbb{E}[G]$;
- CVaR20: empirical lower-tail average at the worst 20%;
- CVaR5: empirical lower-tail average at the worst 5%;
- Loss probability: $P(G<0)$;
- SD: episode-level standard deviation with $ddof=1$;
- Mean-CVaR/common score: $0.5\mathbb{E}[G]+0.5\operatorname{CVaR}_{0.20}(G)$.

The empirical CVaR uses exact fractional lower-tail weighting. A 10,000-observation sample therefore preserves the $0.20N=2000$ and $0.05N=500$ tail boundaries exactly. Across training seeds, the delivered mean and SD aggregate the three seed estimates; episodes are not incorrectly treated as three independent training runs.

The per-seed values are in `results/part4_per_seed_summary.csv`; across-seed means and seed SDs are in `results/part4_across_seed_summary.csv`; stress-minus-normal changes are in `results/part4_stress_minus_normal.csv`.

## 4.4 Main Stress-Test Results

### 4.4.1 Across-seed metric comparison

| Model   | Scenario |        Mean $G$ |           CVaR20 |            CVaR5 | Loss probability |              SD |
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

These values show no universally dominant model. The normal and jump distributions are best summarized through both mean and lower-tail measures, while high volatility reverses the apparent return ranking only in a limited sense: mean return rises, but tail risk becomes substantially worse.

### 4.4.2 Normal environment

In the normal scenario, QR-DQN has the largest mean, 1.5772 ± 0.0230. QR-SRM follows at 1.3548 ± 0.0302. QR-CVaR has the lowest mean, 0.7210 ± 0.0922, but its CVaR20 is -0.3279, compared with -0.7487 for QR-SRM and -1.4031 for QR-DQN. QR-CVaR also has the lowest loss probability, 0.1030, and SD, 0.7320.

This pattern represents the central design distinction: optimizing or approximating lower-tail outcomes produces conservative normal-state behavior, while mean optimization produces a higher average return at greater downside exposure.

### 4.4.3 High-volatility environment

Doubled volatility increases return dispersion for all policies. QR-DQN mean return rises from 1.5772 to 3.2807, and QR-SRM rises from 1.3548 to 3.1011. QR-CVaR rises more modestly, from 0.7210 to 0.9695.

At the same time:

- QR-DQN CVaR20 falls from -1.4031 to -3.3620 and CVaR5 falls from -3.3270 to -7.5643;
- QR-SRM CVaR20 falls from -0.7487 to -2.2891 and CVaR5 falls from -2.3261 to -6.0160;
- QR-CVaR CVaR20 falls from -0.3279 to -1.2001 and CVaR5 falls from -1.5173 to -4.3733.

Loss probability and SD also rise. QR-DQN SD increases from 2.0279 to 4.4599, while QR-SRM increases from 1.4786 to 3.7050. Thus, larger mean estimates under high volatility are accompanied by larger downside tails rather than robust performance improvement.

### 4.4.4 Negative-jump environment

Under $p=0.05$ jumps, QR-DQN achieves the highest mean, 1.9799, but has the lowest CVaR20, -1.5408, and the highest loss probability among the three, 0.1824. QR-SRM obtains mean 1.7033 and CVaR20 -0.8444. QR-CVaR obtains mean 0.8185, CVaR20 -0.2870 and the lowest loss probability, 0.0937.

The jump-minus-normal changes are therefore small for CVaR20 and CVaR5 relative to high volatility:

- QR-CVaR: ΔCVaR20 +0.0409, ΔCVaR5 -0.0746;
- QR-DQN: ΔCVaR20 -0.1377, ΔCVaR5 -0.4566;
- QR-SRM: ΔCVaR20 -0.0958, ΔCVaR5 -0.3726.

In this study, high volatility is more damaging to lower-tail performance than the specified jump process, especially for QR-DQN and QR-SRM.

## 4.5 Stress-minus-Normal Changes

| Model   | Scenario |            ΔMean |          ΔCVaR20 |           ΔCVaR5 |    ΔCommon score | ΔLoss probability |              ΔSD |
| ------- | -------- | ---------------: | ---------------: | ---------------: | ---------------: | ----------------: | ---------------: |
| QR-DQN  | High vol | +1.7036 ± 0.0281 | -1.9589 ± 0.0486 | -4.2374 ± 0.3052 | -0.1277 ± 0.0141 |  +0.0147 ± 0.0037 | +2.4320 ± 0.0621 |
| QR-DQN  | Jump     | +0.4027 ± 0.1754 | -0.1377 ± 0.3306 | -0.4566 ± 0.6187 | +0.1325 ± 0.2529 |  -0.0057 ± 0.0189 | +0.4653 ± 0.0695 |
| QR-CVaR | High vol | +0.2485 ± 0.0478 | -0.8723 ± 0.5017 | -2.8560 ± 1.4113 | -0.3119 ± 0.2746 |  +0.0178 ± 0.0182 | +1.1015 ± 0.4150 |
| QR-CVaR | Jump     | +0.0974 ± 0.0320 | +0.0409 ± 0.0820 | -0.0746 ± 0.1822 | +0.0692 ± 0.0570 |  -0.0093 ± 0.0085 | +0.0643 ± 0.0456 |
| QR-SRM  | High vol | +1.7464 ± 0.1079 | -1.5404 ± 0.1063 | -3.6900 ± 0.2543 | +0.1030 ± 0.0264 |  +0.0254 ± 0.0065 | +2.2264 ± 0.1432 |
| QR-SRM  | Jump     | +0.3485 ± 0.1351 | -0.0958 ± 0.2581 | -0.3726 ± 0.4594 | +0.1264 ± 0.1952 |  -0.0030 ± 0.0164 | +0.4039 ± 0.0562 |

The high-volatility common-score change is negative for QR-DQN (-0.1277) and QR-CVaR (-0.3119), although positive for QR-SRM (+0.1030). Under jumps, all three policies have positive mean-CVaR changes, including QR-DQN (+0.1325), QR-CVaR (+0.0692) and QR-SRM (+0.1264), though seed uncertainty is large for QR-DQN and QR-SRM.

The common-score result should not be interpreted as a return adjusted for utility. It is a descriptive 50/50 combination of mean and CVaR20 specified by the project protocol.

## 4.6 Risk-Return Interpretation

![Mean and CVaR20 across scenarios](../results/part4_mean_cvar20_by_scenario.png)

The mean-CVaR chart shows that QR-DQN and QR-SRM achieve the highest means, particularly under high volatility, while QR-CVaR consistently maintains the least negative CVaR20 in normal and jump environments. The result is a frontier-like trade-off: higher return accompanies wider tails for the expectation-oriented policies.

![Episode-return distributions](../results/part4_return_distributions.png)

The distribution plots show the strongest concentration for QR-CVaR under normal and jump conditions. QR-DQN has the broadest high-volatility distribution. QR-SRM generally lies between these two behaviors, although the jump distribution still exhibits a substantial downside tail.

![Stress-minus-normal mean change](../results/part4_stress_minus_normal_mean.png)

## 4.7 Negative Results and Limitations

### 4.7.1 QR-CVaR over-conservative negative result

QR-CVaR is not a universal success. Its normal mean is 0.7210, lower than both QR-DQN (1.5772) and QR-SRM (1.3548). It also has a high-volatility common-score change of -0.3119 and mean-CVaR score of -0.1153 in the full high-volatility cell. These observations indicate that static CVaR optimization can reduce mean sufficiently to become unattractive when average profit is the decision objective.

Nevertheless, the policy is effective as a downside-control result: it has the lowest normal loss probability, lowest jump loss probability and least negative jump CVaR20 in this experiment. “Over-conservative” is therefore a conditional conclusion, not an overall claim that CVaR training is ineffective.

### 4.7.2 High-volatility mean is not robustness evidence

A positive mean change under high volatility could be mistaken for improved performance. However, QR-DQN's CVaR20 decreases by 1.9589 and CVaR5 decreases by 4.2374. QR-SRM's CVaR20 decreases by 1.5404 and CVaR5 decreases by 3.6900. Their SD increases as well. High-volatility gains are therefore accompanied by more severe lower-tail outcomes and more dispersed episode returns.

### 4.7.3 Model and market limitations

- The policies are trained only on normal volatility and frozen for out-of-sample evaluation. No adaptation or retraining is tested.
- The study uses three independent training seeds. This supports qualitative across-seed uncertainty but is insufficient to estimate a highly precise population effect.
- Episode SD is reported for completeness, but it is not the same as uncertainty about a model average. Across-seed mean ± SD is the primary uncertainty statement.
- The market model is a mean-reverting OU price process with fixed cost coefficients $\phi=0.005$ and $\psi=0.5$, a 10-step horizon and 21 discrete actions.
- The jump process is a calibrated negative shift of $-3\eta_0$, not a parameter estimated from financial market data.
- No explicit bid/ask spread, market impact, slippage, transaction-frequency constraint or realistic capital process is modeled.
- The TradingEnv-v0 inventory variable can exceed $|q|=5$ even though the observation declares that bound. The stress results include the policy behavior under those dynamics; inventory violations are not silently excluded.
- There is no consistent positive initial wealth path $W_0$ and no standard drawdown quantity. Drawdown is therefore not fabricated or reported.

## 4.8 Conclusion

Part 4 finds a meaningful mean-tail trade-off under out-of-sample stress. QR-DQN provides the highest mean and a severe high-volatility tail; QR-CVaR preserves the lowest loss probability and strongest normal/jump CVaR20 at the cost of lower mean; QR-SRM partially intermediates between them and produces the largest high-volatility mean-CVaR/common-score improvement, but it does not dominate all metrics.

The matched-path design, frozen checkpoints and wrapper-equivalence audit make the policy comparison internally controlled. However, the conclusions remain limited to the synthetic TradingEnv-v0 setting, the specified OU/jump processes and three training seeds. The result is evidence of relative policy behavior under this stress protocol, not a direct forecast of real-market profitability.
