# Part 2 — Jiang Chengrui (3 minutes)
## Slide 4 — Research gap and hypotheses
Original: risk objectives in mean-reversion trading. Extension: frozen policies under market distribution shift. Questions: mean vs tail, robustness, mixed SRM trade-off.
## Slide 5 — Market stress design
OU exact transition; state price/inventory/time; 10 steps; normal sigma=1, high volatility sigma=2, jump sigma=1 plus Bernoulli(.05) shock -3 eta0 (proposed). Train normal, freeze, evaluate matched paths. 
## Slide 6 — Common evaluation
QR-DQN mean; QR-CVaR worst 20%; QR-SRM half mean plus half CVaR20. Compare mean, CVaR20, CVaR5, loss probability, common score and stress-minus-normal change. No findings yet.
## Speaking script
Building on the original paper, our extension asks whether risk-sensitive trading policies remain effective when market conditions change. The authors already demonstrate how different risk spectra shape returns in a mean-reversion environment. We therefore focus on robustness rather than simply reproducing their experiments.

Our financial setting follows the original Ornstein–Uhlenbeck model. The price tends to revert toward a long-run level, but random shocks create trading opportunities and risks. The agent observes price, inventory and time, and decides how much to buy or sell. Transaction costs and a terminal inventory penalty discourage excessive trading and holding.

We propose training all three policies under normal conditions and then freezing them. We evaluate them in the original environment, a market with twice the volatility, and a market with occasional negative price jumps. The jump calibration is a stylized stress assumption, not an estimate from real market data. To make comparisons fair, the policies face the same simulated price paths, while other parameters remain fixed.

The three objectives are expected return, lower-tail CVaR at twenty percent, and a weighted combination of expected return and CVaR. We evaluate all models using the same metrics, including average discounted reward, CVaR at twenty and five percent, loss probability and a common mean-CVaR score. We also compare each model's stressed performance with its normal-market performance.

Our hypothesis is that risk-sensitive objectives may protect the downside, while the mixed objective may offer a useful compromise. However, higher volatility can also create more mean-reversion opportunities, so we do not assume that stress necessarily reduces average reward. These are hypotheses to be tested, not conclusions. I will now hand over to the implementation section, which explains how we operationalize this design.
