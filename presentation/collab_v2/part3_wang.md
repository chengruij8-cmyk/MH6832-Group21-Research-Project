# Part 3 — Wang Zhenyu | Slides 7–9

Editable V2 review draft. Target 180 seconds. The architecture and baseline slides are native editable tables in PowerPoint.

## Slide 7 — Three models, different state representations (60 s)
On slide:
| Model | Objective | State | Frozen auxiliary |
|---|---|---|---|
| QR-DQN | E[G] | (P,q,t) | None |
| QR-CVaR | CVaR20 | (P,q,t,b) | Initial threshold |
| QR-SRM | .5 mean + .5 CVaR20 | (P,q,t,S,C) | Initial-state quantiles |
- Shared 4 × 64 SiLU; 21 actions × 50 quantiles.
- Compare end-to-end algorithm designs, not isolated causal risk-objective effects.

Speaker notes:
We use the authors’ public distributional reinforcement learning implementation. All three models share a four-layer, sixty-four-unit SiLU backbone and estimate fifty return quantiles for each of twenty-one actions. QR-DQN uses price, inventory and time. Static QR-CVaR adds a running threshold; QR-SRM adds accumulated discounted reward and the discount factor. Their auxiliary parameters and action-selection rules differ. These distinctions are necessary for static risk objectives. Our comparison therefore concerns complete algorithm designs, not the isolated causal effect of changing the risk measure.

## Slide 8 — Training protocol and engineering audit (60 s)
On slide:
- Normal-only training: 500k steps × 9 reported checkpoints = 4.5M steps.
- Seeds 1–3; gamma=.99; LR=.00025; 50 quantiles; batch 256; evaluation seed 42.
- Pinned upstream implementation; network differs from Appendix K prose; inventory bound not enforced.
- Independent checkpoint and raw replay still pending.

Speaker notes:
The reported protocol trains each algorithm for five hundred thousand steps on the normal market, using seeds one, two and three. That gives nine runs and four point five million training steps. We set gamma to zero point nine nine, the learning rate to two point five times ten to the minus four, fifty quantiles and batch size two hundred fifty-six. The public network differs from the paper’s appendix description, and the inventory bound is not enforced. We preserve and disclose these features. Checkpoint and raw-episode replay still require independent verification.

## Slide 9 — Normal market: the expected trade-off emerges (60 s)
On slide:
| Model | Mean G | CVaR20 | Common J | Inventory breach* |
|---|---:|---:|---:|---:|
| QR-DQN | 1.577 | -1.403 | .087 | 60.79% |
| QR-CVaR | .721 | -.328 | .197 | 6.32% |
| QR-SRM | 1.355 | -.749 | .303 | 26.17% |
SRM retains 85.9% of DQN mean and reduces magnitude of negative CVaR20 by 46.6%.
*Inventory is from Wang's separate baseline audit; primary reward figures use Yu's Part 4 snapshot.

Speaker notes:
In the normal market, DQN has the highest mean but the weakest lower-tail CVaR. QR-CVaR provides the strongest absolute downside protection and sacrifices mean reward. SRM retains about eighty-six percent of DQN’s mean and reduces the magnitude of its negative CVaR twenty by about forty-seven percent. The separate inventory audit shows fewer breaches for risk-sensitive policies, though none guarantees compliance. All primary reward comparisons use the same Part 4 normal baseline as the stress analysis. Yu will now present how these results change under market stress.

## Your editable space
- You can substitute a verified learning curve for some training detail on slide 8 or 9.
- Prefer a readable figure rather than a dense architecture table if it better fits your talk.
- Keep the common baseline consistent; distinguish reported training from independent replay and avoid claiming formal convergence.
- Review notes: [ ] owner checked [ ] configuration verified [ ] timed rehearsal.

Sources: [Wang's presentation](../part3_wang.md), [training configuration](../../experiments/training_config.json), [baseline inventory audit](../../research/baseline_inventory_audit.md).
