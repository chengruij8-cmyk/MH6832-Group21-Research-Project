# Part 2 — Jiang Chengrui | Slides 4–6

Editable V2 review draft. Target 180 seconds; focus on the financial extension and common evaluation. Preference results are jointly presented on slide 11 and backup 13.

## Slide 4 — From risk preference to robustness (50 s)
On slide:
- Original: compare risk objectives within a given mean-reverting market.
- Extension: train in normal OU; freeze nine policies' weights and auxiliary risk parameters; evaluate three scenarios.
- Question: do risk–return advantages survive market distribution shifts?

Speaker notes:
Our research asks whether risk-sensitive policies retain their risk-return properties when market dynamics change. We extend the original mean-reversion trading experiment, rather than proposing a new algorithm. First, three algorithms are trained in the normal market across three seeds. Then we freeze the learned weights and auxiliary risk parameters and evaluate those same policies under three market scenarios. Freezing separates robustness of an existing policy from adaptation through retraining. Our aim is to identify when each policy works well and when its advantage disappears.

## Slide 5 — One OU market, three test scenarios (70 s)
On slide:
- P_next = 1 + 0.8187(P−1) + eta Z − 0.8613 B.
- Normal: sigma=1, eta=.2871; High volatility: sigma=2, eta=.5742.
- Jump: sigma=1, B~Bernoulli(.05) per step; B=0 otherwise.
- Illustrative price paths only. One-sided jump also shifts conditional mean.
- Retain transaction costs and terminal inventory penalty.

Speaker notes:
We retain the original Ornstein–Uhlenbeck market, including transaction costs and a terminal inventory penalty. Prices tend toward a long-run mean, with random shocks described by the exact discrete transition. The normal market uses volatility one; the high-volatility scenario doubles it. The jump scenario subtracts zero point eight six one three with five percent probability each step. Over ten steps, the chance of at least one jump is about forty percent. Negative jumps also shift the conditional mean, so this is a stylized downside stress, not a pure volatility change. The illustrative paths are not actual model returns.

## Slide 6 — A common risk–return evaluation (60 s)
On slide:
- J = 0.5 E[G] + 0.5 CVaR20(G).
- Mean discounted reward, CVaR20/CVaR5, loss probability.
- 3 algorithms × 3 seeds × 3 scenarios = 27 cells; 10,000 reported episodes per cell.
- Matched innovations; across-seed mean ± sample SD; absolute stressed risk vs stress-minus-normal.

Speaker notes:
We evaluate all policies using mean discounted reward, CVaR at twenty and five percent, loss probability, and a common equal-weight mean-CVaR score. The score matches SRM’s training objective, so we also compare separate risk measures and alternative evaluation weights. Three algorithms, three training seeds, and three scenarios give twenty-seven cells, each reporting ten thousand episodes. Shared random innovations support fairer comparisons. We report across-seed variation and distinguish absolute stressed performance from changes relative to normal conditions. Wang will now explain the implementation and training.

## Your editable space
- Choose a short OU example or explain the buy-low/sell-high intuition in your own words.
- Keep the jump sign/probability, frozen-policy definition and evaluation matrix consistent.
- Coordinate slide 11's preference explanation with Yu; backup 13 is yours to answer.
- Review notes: [ ] owner checked [ ] wording aligned [ ] timed rehearsal.

Sources: [financial design](../../research/research_design.md), [protocol](../../research/experiment_protocol_v2.md), [risk metrics](../../research/risk_metrics.md), [preference results](../../research/stress_preference_findings.md).
