# Financial application and research design — Jiang Chengrui
## Source and research gap
Moghimi & Ku (2025), section 6.2, Table 2, Appendix J.2 and K; upstream custom_envs.py and README. The original study compares risk objectives in mean-reversion trading. Our proposed extension tests frozen policies under distribution shift, not a claim of a new RL algorithm.
## Model
OU: dP = kappa(theta-P)dt + sigma dW. Exact transition P_next=theta+(P-theta)exp(-kappa*dt)+eta*Z, eta=sigma*sqrt((1-exp(-2*kappa*dt))/(2*kappa)).
Upstream defaults: theta=1, kappa=2, sigma=1, horizon=1, 10 steps, dt=.1, 21 actions from -2 to 2, phi=.005, psi=.5, initial P=1 and inventory=0. Gamma=.99. eta=.2871. Inventory q_next=q+a. Reward=-P*a-phi*a^2; final reward additionally includes q_N*P_N-psi*q_N^2.
## Research questions and hypotheses
H1 risk-neutral may have higher normal mean; H2 static CVaR may improve lower-tail outcomes; H3 mixed SRM may balance mean and downside; H4 rankings may change under stress. All are hypotheses, not findings.
## Protocol
Train QR-DQN, QR-CVaR(alpha=.2), QR-SRM(WSCVaR alphas=.2,1 weights=.5,.5) in normal market. Freeze policies and risk parameters. Evaluate matched independent paths: normal sigma=1; high volatility sigma=2; jump scenario sigma=1 with Bernoulli(.05) negative jump of 3*baseline eta per transition (proposed, uncalibrated). Optional sensitivity p=.02,.10 or magnitude 2,4 eta. Keep all other parameters fixed. Use three training seeds initially, 10,000 test episodes per scenario/seed if feasible; separate training and test randomness. Report actual budgets and deviations.
## Implementation caveats
Upstream uses global np.random.normal, so reset(seed) alone does not guarantee common paths; pre-generate innovations and jump uniforms. Inventory max_q=5 is declared but step does not enforce it; audit violations, preserve upstream dynamics for primary comparison, optionally rerun all models with consistent bounds. OU can be negative; interpret as stylized spread, not literal equity price. Do not infer real-market performance. High volatility can increase trading opportunities; negative jumps may benefit short positions. Compare discounted reward, not percentage return.
## Interpretation
Compare absolute stress scores and stress-minus-normal changes per seed. Discuss mean/tail trade-off, downside deterioration, potential position and turnover mechanisms only if logged. No results yet.
Sources: https://proceedings.mlr.press/v267/moghimi25a.html ; https://github.com/MehrdadMoghimi/QRSRM/blob/main/custom_envs.py
