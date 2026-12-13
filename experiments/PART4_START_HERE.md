# Yu Qing — Part 4 starter
Read Jiang's protocol and handoff: https://github.com/chengruij8-cmyk/MH6832-Group21-Research-Project/blob/financial-research/research/results_handoff.md.
Obtain Wang's frozen checkpoints, loader and configs. Pre-generate independent Gaussian innovations and jump uniforms, match episode IDs across policies and scenarios. Normal sigma=1; high sigma=2; jump p=.05 per step, magnitude 3 baseline innovation SD; confirm with team. Preserve all other settings; no retraining or test tuning. Audit inventory and RNG. Use target 10000 episodes per cell if feasible; record actual counts.
Deliver raw episode CSV, per-seed summary, across-seed mean/SD, stress-minus-normal changes, plots with units and uncertainty. Use Jiang's risk_metrics.py from financial-research. Primary mean/CVaR20; secondary CVaR5, loss probability, mean-CVaR, SD. No fabricated values. Discuss negative results and limitations with Jiang.
Slides 10 stress results, 11 risk-return, 12 findings/limitations; presentation/part4_yu.md and report/part4_yu.md. Issues #6 Dec16 and #7 Dec17.
CSV header: model,train_seed,scenario,episode_id,discounted_reward
