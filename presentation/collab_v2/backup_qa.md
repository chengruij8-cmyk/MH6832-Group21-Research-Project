# Backup slides 13–15 — use only in Q&A

## Slide 13 — Why no common interval under jumps? (Jiang)
Jump seed 1:
| Model | Mean | CVaR20 | J(.5) |
|---|---:|---:|---:|
| DQN | 2.1715 | -1.3405 | .4155 |
| CVaR | .8026 | -.2739 | .2644 |
| SRM | 1.5600 | -1.1922 | .1839 |
For SRM to beat DQN, lambda > 80.49%; to beat CVaR, lambda < 45.20%. No overlap. Compare fixed-policy inequalities, not confidence intervals.

## Slide 14 — Full primary results
| Scenario | Model | Mean | CVaR20 | CVaR5 | Score | Loss probability |
|---|---|---:|---:|---:|---:|---:|
| Normal | DQN | 1.577 | -1.403 | -3.327 | .087 | 18.81% |
| Normal | CVaR | .721 | -.328 | -1.517 | .197 | 10.30% |
| Normal | SRM | 1.355 | -.749 | -2.326 | .303 | 13.99% |
| High vol | DQN | 3.281 | -3.362 | -7.564 | -.041 | 20.28% |
| High vol | CVaR | .970 | -1.200 | -4.373 | -.115 | 12.08% |
| High vol | SRM | 3.101 | -2.289 | -6.016 | .406 | 16.53% |
| Jump | DQN | 1.980 | -1.541 | -3.784 | .220 | 18.24% |
| Jump | CVaR | .818 | -.287 | -1.592 | .266 | 9.37% |
| Jump | SRM | 1.703 | -.844 | -2.699 | .429 | 13.69% |

## Slide 15 — Evidence, reproducibility and references
Moghimi, M. & Ku, H. (2025). Beyond CVaR: Leveraging Static Spectral Risk Measures for Enhanced Decision-Making in Distributional Reinforcement Learning. ICML, PMLR 267. [Paper](https://proceedings.mlr.press/v267/moghimi25a.html), [upstream code](https://github.com/MehrdadMoghimi/QRSRM).
Available: 27 summary cells, summary-level audit, six unit tests, preference plots. Still outstanding independently: nine checkpoint binaries, six auxiliary files, raw episodes and path/freeze audits. Do not claim full independent replay or identical architecture to paper prose.

## Short Q&A
- Why freeze? Robustness rather than adaptation.
- Why 50/50? Interpretable shared criterion; same as SRM training objective, so report separate metrics and alternative weights.
- Why no jump interval? The seed-1 inequality bounds do not overlap.
- Can SRM guarantee position limits? No, a reward-based risk objective is not a hard constraint.
- Why no drawdown? The simulator does not provide a consistent positive wealth process.
- Why only 3 seeds? Computational budget; comparisons descriptive, not statistical significance.
