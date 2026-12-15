# Baseline findings — 14 December 2026
Source: model-implementation at 10 commits ahead of main, experiments/metrics/baseline_normal_summary.csv and baseline_normal_by_seed.csv. Team-reported results, not independently rerun.
| Model | Mean | CVaR20 | CVaR5 | Loss probability | Common score | Inventory violation episode rate |
|---|---:|---:|---:|---:|---:|---:|
| QR-DQN | 1.577209 | -1.403065 | -3.326940 | .188067 | .087072 | .6079 |
| QR-CVaR | .721031 | -.327890 | -1.517289 | .102967 | .196571 | .0632 |
| QR-SRM | 1.354780 | -.748651 | -2.326078 | .139933 | .303065 | .2617 |
Three seeds, 500k training steps each, 10000 evaluation episodes per seed. SRM has highest prespecified common score, CVaR best tail, DQN highest mean. SRM sacrifices 14.1% mean versus DQN and reduces magnitude of negative CVaR20 by 46.6%. Inventory violations are material; max_q=5 is not enforced. Mean turnover 15.3068, 9.1340, 11.9388 respectively; association not causal evidence. Discounted reward is not percentage return. No stress conclusion yet. Original paper weighted spectrum 2 differs from our mixture.
Next: obtain actual checkpoints and raw matched episode data from Wang/Yu; verify seed/scenario IDs and shock provenance. Do not pool episodes as independent trained models.
