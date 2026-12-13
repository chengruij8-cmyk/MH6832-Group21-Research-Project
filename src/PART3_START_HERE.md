# Wang Zhenyu — Part 3 starter
Upstream https://github.com/MehrdadMoghimi/QRSRM. Verify license and pin SHA before copying code. Inspect README/train.py/evaluate.py/custom_envs.py and CLI help. Install dependencies in isolated environment; record Python/package versions.
Read https://github.com/chengruij8-cmyk/MH6832-Group21-Research-Project/blob/financial-research/research/experiment_protocol_v2.md.
Smoke-test each algorithm before long training. Verify static CVaR and WSCVaR settings, saved auxiliary parameters, checkpoint loading, actual gamma, quantile count, LR and seeds. Target 3 seeds and 500k steps per model/seed if feasible; record actual budget. Train only normal sigma=1. Audit inventory bounds and global RNG; agree changes with Yu/Jiang. Do not silently change dynamics.
Deliver src/setup.md (SHA, license, commands, dependencies), experiments/training_config.json, training logs and checkpoint manifest (paths, seed, algorithm, steps, risk parameters, loader). Large checkpoints may use external shared storage; do not commit secrets. Baseline metrics and actual training plots. presentation/part3_wang.md slides 7 architecture, 8 setup, 9 baseline; report/part3_wang.md. Issues #4 Dec13, #5 Dec15.
## Run manifest template
algorithm,seed,steps,checkpoint_path,config_path,log_path,status
[Fill actual runs; no invented values]
