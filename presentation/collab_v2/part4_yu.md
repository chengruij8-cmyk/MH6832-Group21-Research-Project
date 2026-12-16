# Part 4 — Yu Qing | Slides 10–12

Editable V2 review draft. Target 180 seconds. Native chart data on slides 10 and 11 can be edited in PowerPoint. Slide 11 includes Jiang's additional analysis; agree on attribution and handoff.

## Slide 10 — Higher mean does not mean lower risk (60 s)
On slide: grouped editable charts of across-seed mean and CVaR20; higher is better on both.
| Scenario | DQN Mean / CVaR20 | CVaR Mean / CVaR20 | SRM Mean / CVaR20 |
|---|---|---|---|
| Normal | 1.5772 / -1.4031 | .7210 / -.3279 | 1.3548 / -.7487 |
| High vol | 3.2807 / -3.3620 | .9695 / -1.2001 | 3.1011 / -2.2891 |
| Jump | 1.9799 / -1.5408 | .8185 / -.2870 | 1.7033 / -.8444 |

Speaker notes:
Across the twenty-seven reported evaluation cells, all three models achieve higher average discounted reward under high volatility. DQN reaches three point two eight, while SRM reaches three point one zero. However, all three models have worse lower-tail CVaR. QR-CVaR retains the strongest absolute tail protection in every scenario. Under jumps, SRM’s CVaR is worse than its own normal baseline, although better than DQN in the jump market. Higher average reward therefore does not demonstrate lower risk.

## Slide 11 — The SRM advantage depends on risk preference (65 s)
On slide:
| Scenario | DQN J | CVaR J | SRM J |
|---|---:|---:|---:|
| Normal | .08704 | .19657 | .30306 |
| High vol | -.04061 | -.11531 | .40604 |
| Jump | .21953 | .26575 | .42945 |
J(lambda) = (1−lambda)E[G] + lambda CVaR20.
Strict common SRM interval: Normal (30.16%, 58.10%); High vol (24.22%, 57.42%); Jump none. At lambda=.5 wins 3/3, 3/3, 2/3 seeds.

Speaker notes:
SRM achieves the highest average equal-weight common score in each scenario, but the ranking depends on risk preference. Jiang’s additional analysis varies the evaluation weight without retraining and finds where SRM strictly beats both alternatives in all three seeds. The common interval is about thirty to fifty-eight percent in normal conditions and twenty-four to fifty-seven percent in high volatility. Under negative jumps it disappears. At the equal weight, SRM wins three of three seeds in normal and high volatility, and two of three in jumps. These are descriptive preference intervals, not confidence intervals.

## Slide 12 — A conditional compromise, not a universal winner (55 s)
On slide:
- DQN highest mean; CVaR best absolute tail protection; SRM highest average common score.
- No all-seed SRM preference interval under negative jumps.
- Limitations: synthetic OU, 3 seeds, unenforced inventory bound, fixed horizon and costs, no independent full replay.
- Next: hard constraints, calibrated stress, more seeds.

Speaker notes:
Our conclusion is a conditional compromise, not a universal winner. DQN has the highest average reward, CVaR has the strongest absolute tail protection, and SRM leads on our common score. The jump experiment reveals limits to consistent dominance. We use a synthetic mean-reverting market, fixed costs, discrete actions, a ten-step horizon and only three training seeds. Inventory bounds are not enforced, and full independent replay is outstanding. Future research could impose hard position limits and use calibrated market stresses with more seeds. Thank you; we welcome your questions.

## Your editable space
- Use your verified return distribution or stress-minus-normal figure if preferred, without overcrowding.
- Keep key metrics and the negative jump wording correct; distinguish absolute CVaR from changes relative to normal.
- Confirm the slide 11 allocation with Jiang. Add a backup if needed, not an extra main slide.
- Review notes: [ ] owner checked [ ] data sources verified [ ] timed rehearsal.

Sources: [27 reported cells](../../results/part4_per_seed_summary.csv), [Yu's analysis](../../report/part4_yu.md), [preference findings](../../research/stress_preference_findings.md).
