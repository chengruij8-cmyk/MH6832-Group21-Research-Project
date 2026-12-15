# Independent stress-result analysis — Jiang
Source: stress-testing/results/part4_per_seed_summary.csv blob 8c06c4f199ea07ae9003ce56b1f7612e0af6a3fe. Direct computation on 27 unique reported cells, each 10000 episodes; common score identity and CVaR ordering passed. Raw episodes and checkpoint replay not verified. QR-DQN seed 3 normal differs slightly from Wang baseline (mean 1.550681824 vs 1.550811795); use Yu's internally consistent stress baseline pending reconciliation.

Fixed-policy strict SRM preference intervals (lambda is CVaR20 weight):
```json
[
  {
    "s": "normal",
    "bounds": [
      [
        0.24589374212648438,
        0.5809680292792333
      ],
      [
        0.30161702481539493,
        0.5848157587176068
      ],
      [
        0.20993003128511784,
        0.6489331343376387
      ]
    ],
    "common": [
      0.30161702481539493,
      0.5809680292792333
    ],
    "wins": 3
  },
  {
    "s": "high_vol",
    "bounds": [
      [
        0.13389662889174714,
        0.8059676783098166
      ],
      [
        0.24223519216339798,
        0.5742228355224371
      ],
      [
        0,
        0.6364804334725278
      ]
    ],
    "common": [
      0.24223519216339798,
      0.5742228355224371
    ],
    "wins": 3
  },
  {
    "s": "jump",
    "bounds": [
      null,
      [
        0.2793567623748193,
        0.706374242146028
      ],
      [
        0,
        0.7260066659053676
      ]
    ],
    "common": null,
    "wins": 2
  }
]
```
High volatility: SRM common score .4060 vs DQN -.0406 and CVaR -.1153; SRM score rises .1030 despite CVaR20 falling 1.5404. Jump: SRM average score .4294 leads but seed 1 loses to DQN and CVaR. No universal dominance. Three seeds are descriptive. Negative jumps do not necessarily reduce mean. Report absolute tail risk and stress deltas separately. Ask Yu to correct slide 10 wording: SRM jump CVaR20 worsens versus its own normal, but is better than DQN in jump. Request raw episode and freeze/path audit files or shared location.
