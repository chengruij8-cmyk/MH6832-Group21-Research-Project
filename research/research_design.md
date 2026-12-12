# Part 2 — Financial research (Jiang)

Primary question: How does market stress affect the risk-return trade-off of QR-SRM relative to QR-DQN and static QR-CVaR?

Hypotheses (not findings): risk-neutral policy may earn higher mean return; tail-sensitive policies may reduce losses; mixed objective may balance the two; stress may change rankings.

Proposed design: train on normal mean-reverting prices; freeze policies; evaluate on independent normal, 2x volatility and negative-jump paths. Keep horizon, costs and action constraints fixed. Use shared paths across policies within each seed. Confirm actual upstream environment and calibrate shock size/probability before testing. Report sensitivity and uncertainty. Jiang and Yu interpret results jointly.
