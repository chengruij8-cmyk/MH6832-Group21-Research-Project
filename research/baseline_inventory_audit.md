# Baseline risk and inventory audit
Source: main/experiments/metrics/baseline_normal_by_seed.csv, blob 28bc413af79326782cd2fff15e622a5ab5797a14. Arithmetic averages over three training seeds, computed directly from nine reported rows. No checkpoint replay.

| Model | mean | cvar_20 | cvar_05 | loss_prob | inv_violation_ep_rate | mean_turnover | mean_signed_q |
|---|---:|---:|---:|---:|---:|---:|---:|
| qrdqn | 1.577209 | -1.403065 | -3.326940 | 0.188067 | 0.607900 | 15.306800 | -0.935507 |
| qrcvar | 0.721031 | -0.327890 | -1.517289 | 0.102967 | 0.063200 | 9.134033 | -0.527676 |
| qrsrm | 1.354780 | -0.748651 | -2.326078 | 0.139933 | 0.261700 | 11.938780 | -0.619575 |

Inventory violation rates are episode-level frequencies, not hard-limit compliance. All models breach the declared bound in some episodes. QR-SRM reduces exposure relative to QR-DQN but does not guarantee feasibility. Negative average signed inventory means downward jumps need not harm every policy. Do not infer causality from these descriptive averages. Stress CSV unavailable at audit time.
