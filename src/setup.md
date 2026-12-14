# QRSRM Upstream Audit, Isolated Environment Setup & Verification (`src/setup.md`)

- **Project:** MH6832 Group 21 Research Project — Robustness of Spectral Risk-Sensitive Distributional RL Under Market Stress
- **Part 3 Owner:** Wang Zhenyu (Issues **#4 Dec 13** — Upstream Audit, Setup & Smoke Tests; **#5 Dec 15** — 500k-Step Multi-Seed Training, Checkpoint Manifest & Baseline)
- **Protocol Reference:** `research/experiment_protocol_v2.md` (*Proposed protocol v2 — 13 December 2026*)
- **Reference Paper:** Mehrdad Moghimi & Hyejin Ku (2025), *"Beyond CVaR: Leveraging Static Spectral Risk Measures for Enhanced Decision-Making in Distributional Reinforcement Learning"*, Proceedings of the 42nd International Conference on Machine Learning (ICML 2025, PMLR 267).

---

## 1. Upstream Repository Pinning & License Audit

### 1.1 Pinned Commit SHA & Vendored File Integrity
- **Upstream URL:** https://github.com/MehrdadMoghimi/QRSRM
- **Pinned Commit SHA:** `ed267453bc326f0ff79f4a530480ffc6232906ba` (commit timestamp `2025-12-29 20:17:34`)
- **Vendored Location:** `upstream/QRSRM/` (**unmodified**; verified by SHA-256 checksums below)

| File (`upstream/QRSRM/`) | Size (Bytes) | SHA-256 Checksum |
|---|---:|---|
| `.gitignore` | 24 | `f890d42f4ce4a2f2a009bbce2c4ed5040b85daf2e6fe980240bdf361a9fc823b` |
| `README.md` | 8,358 | `aacb8247f3de2cff318c5ce20d8f0444e6a45485b03476f3173bce4d5ab64748` |
| `custom_envs.py` | 18,660 | `928e21fa0647bf9857c497e14f5082192fe3c1f52a03557789aece4ad3486647` |
| `environment.yml` | 305 | `8d3d0b383af978b979504a33724a231c0ad0947b0b2817371b7226278422e048` |
| `evaluate.py` | 8,125 | `c2d1bca3221088df0682960bb953c458d435436c320ce303f1a4464efec57f40` |
| `qrcvar.py` | 17,476 | `996fb319766d13fd05ef0f7063c706b87ae894386b71312073d228c22e33e85c` |
| `qrdqn.py` | 13,807 | `b6dbe36398a56d1a26cb00244a70aff70ce75b0f1d38c16f690c63be768de247` |
| `qricvar.py` | 14,193 | `ef83f52dd96a75db5b296d094fb4f312c9eaacd18c6f260c54d23a27894b4b20` |
| `qrsrm.py` | 19,852 | `53af425c4c05aa866b6f5bd773849612f9814b54da90c2b624409a497d509e55` |
| `requirements.txt` | 270 | `b51fe504cefe876edd22de24804b6734d959a0ed0b21e813b1f8c3574e18b601` |
| `train.py` | 7,161 | `5d1b09b13906ccfdf2d9d6d3f50c21964a96f30be629accd637159c4eb1c656a` |
| `utils.py` | 32,918 | `1434c96fc81471ce343e445a527214a70fe7398e5866d97cf838020023977264` |

### 1.2 License Verification
1. **Declared License:** `upstream/QRSRM/README.md` (lines 314–316) explicitly declares **`[MIT License](LICENSE)`**.
2. **Codebase Lineage:** `qrdqn.py`, `qrcvar.py`, `qricvar.py`, and `qrsrm.py` carry header attribution to the CleanRL `c51.py` single-file implementation (`https://github.com/vwxyzjn/cleanrl`), which is licensed under the **MIT License**.
3. **Audit Finding:** At pinned SHA `ed267453bc326f0ff79f4a530480ffc6232906ba`, the physical `LICENSE` text file linked by `README.md` is omitted from the upstream repository root. We preserve full attribution to Moghimi & Ku (2025) and CleanRL and keep `upstream/QRSRM/` completely unmodified.

---

## 2. Isolated Environment & Locked Package Versions

Upstream `environment.yml` targets `python=3.10`, and `requirements.txt` specifies lower bounds (`torch>=2.0.0`, `gymnasium>=0.29.0`, `stable-baselines3>=2.0.0`, `numpy>=1.24.0`, `pandas>=2.0.0`, `tensorboard>=2.13.0`, `tqdm>=4.65.0`, `matplotlib>=3.7.0`, `seaborn>=0.12.0`). All experiments run in an isolated virtual environment locked in `requirements-lock.txt`:

- **OS / Platform:** `Windows-10-10.0.26200-SP0` (`AMD64`, 18 logical CPU cores; CPU execution `--no-cuda` / `--cuda False`)
- **Python Runtime:** `CPython 3.10.22 (MSC v.1944 64 bit)`
- **Core Locked Packages (`requirements-lock.txt`):**

| Package | Locked Version | Role |
|---|---|---|
| `torch` | `2.5.1+cpu` | Quantile Q-networks, Huber quantile loss, Adam + `ExponentialLR` |
| `gymnasium` | `0.29.0` | `TradingEnv-v0`, `SyncVectorEnv`, `SCAwareObservation`, `BAwareObservation` |
| `stable-baselines3` | `2.3.2` | Off-policy `ReplayBuffer` (`buffer_size=10000`, `batch_size=256`) |
| `numpy` | `1.26.4` | OU price transitions, quantile grids, Common-Random-Numbers shocks |
| `pandas` | `2.2.3` | Outer auxiliary state serialization (`b_0_df.pkl`, `theta_0_df.pkl`) & CSV tables |
| `tensorboard` | `2.18.0` | `SummaryWriter` & `EventAccumulator` scalar extraction |
| `matplotlib` / `seaborn` | `3.9.4` / `0.13.2` | Training learning-curve & evaluation plots |
| `tqdm` | `4.67.1` | Progress logging |

---

## 3. Source-Code & CLI Inspection (`README.md`, `train.py`, `evaluate.py`, `custom_envs.py`)

### 3.1 CLI Help & Hyperparameter Discrepancies Resolved
Inspecting `python train.py --help`, `python evaluate.py --help`, and the individual algorithm scripts (`qrdqn.py`, `qrcvar.py`, `qrsrm.py`) against Moghimi & Ku (2025) §6.2, Table 6, Appendix J.2, and Appendix K revealed five critical details:

| Parameter / Component | Paper (Table 6 / App. J.2 & K) | Upstream CLI Default (`ed267453...`) | Protocol v2 Resolution |
|---|---|---|---|
| Learning rate (`--learning-rate`) | **`2.5e-4`** (`0.00025`, Table 6) | `3e-4` in `README.md`, `train.py`, and all `qr*.py` scripts | Explicitly pass `--learning-rate 0.00025` across all models. Note: all upstream scripts also apply `ExponentialLR(optimizer, gamma=0.999)` every `scheduler_frequency=500` steps after `learning_starts=10000`. |
| Discount factor (`--gamma`) | **`0.99`** (App. J.2 & Table 6) | `0.99` in `train.py`, **but `1.0` in `qrdqn.py`, `qrcvar.py`, `qrsrm.py`** | Explicitly pass `--gamma 0.99` to every training invocation and verify `args["gamma"] == 0.99` upon checkpoint load. |
| Quantiles & Batch (`--n-quantiles`, `--batch-size`) | `N = 50`, `batch = 256` (Table 6) | `50`, `256` (`buffer_size = 10000`, `learning_starts = 10000`, `train_frequency = 10`) | Explicitly pass `--n-quantiles 50 --batch-size 256 --buffer-size 10000`. |
| Exploration schedule | $\epsilon$-greedy fraction (App. K) | `start_e=1.0 -> end_e=0.01` over `exploration_fraction=0.5` (first 250k of 500k steps) | Retain upstream linear decay over 50% of `total_timesteps`. |
| Network architecture | App. K prose says *"three hidden layers, each with 128 neurons"* | All four `qr*.py` scripts implement **4 hidden layers $\times$ 64 `SiLU` units** (`init.normal_(std=1/(2*sqrt(3)))`) | Preserve unmodified upstream `4 x 64 SiLU` network across all models; document architectural difference (`3D` vs `4D` vs `5D` input dimension). |

### 3.2 Static CVaR (`qrcvar.py`) & Static WSCVaR (`qrsrm.py`) Settings & Auxiliary Parameters
1. **`QR-DQN` (`qrdqn.py`) — Risk-Neutral Expectation $\mathbb{E}[G]$:**
   - **Input state:** $X_t = (P_t, q_t, t) \in \mathbb{R}^3$.
   - **Greedy action:** $\arg\max_a \frac{1}{N}\sum_{j=1}^N \theta_j(X_t, a)$.
   - **Saved artifact:** `<run_dir>/qrdqn.cleanrl_model` (`{"model_weights": state_dict, "args": vars(args)}`). No auxiliary `.pkl` file.
2. **`QR-CVaR` (`qrcvar.py --alpha 0.2`) — Static $\text{CVaR}_{0.20}(G)$:**
   - **Input state:** $(X_t, b_t) = (P_t, q_t, t, b_t) \in \mathbb{R}^4$ via `BAwareObservation`, with initial threshold $b_0$ at reset and recursion $b_{t+1} = (b_t - r_t / \text{norm}) / \gamma$.
   - **Greedy action:** $\arg\min_a \frac{1}{N}\sum_{j=1}^N \max(0,\, b_t - \theta_j(X_t, b_t, a))$ (maximizes $\mathbb{E}[(G - b_t)^-]$).
   - **Outer optimization & saved auxiliary parameter:** Every `b_frequency = 500` steps after `learning_starts = 10000`, evaluates initial states across the 4,001-point grid `b_linspace = np.linspace(-10.0, 10.0, 4001)` to maximize $b - \frac{1}{\alpha}\mathbb{E}[(b - G)^+]$, appending $b_0$ to **`<run_dir>/b_0_df.pkl`** (`pandas.Series`). At evaluation time, `b_0 = float(b_0_df.iloc[-1])` **must** be loaded and frozen in `BAwareObservation`.
3. **`QR-SRM` (`qrsrm.py --risk-measure WSCVaR --alphas 0.2,1.0 --weights 0.5,0.5`) — Static 50/50 Mean–CVaR Mixture $0.5\,\text{CVaR}_{0.20}(G) + 0.5\,\mathbb{E}[G]$:**
   - **Input state:** $(X_t, s_t, c_t) = (P_t, q_t, t, s_t, c_t) \in \mathbb{R}^5$ via `SCAwareObservation`, with $s_0=0, c_0=1$ and recursion $s_{t+1} = s_t + c_t r_t/\text{norm}$, $c_{t+1} = \gamma c_t$.
   - **Discretized spectrum $\tilde{\mu}$ (`calculate_mu_function`):** On the 51-point grid $\tau_i = i/50$, `weighted_sum_of_cvar` evaluates $\phi(\tau_i) = 3.0$ for $i \in \{0,\dots,10\}$ ($\tau_i \le 0.20$) and $\phi(\tau_i) = 0.5$ for $i \in \{11,\dots,50\}$. Thus `mu` has length 51 with **only two non-zero entries**: `mu[10] = 2.5` (weight $0.5 / 0.2$ at the $\alpha = 0.20$ kink) and `mu[50] = 0.5` (weight $0.5$ on the expectation $\mathbb{E}[G]$).
   - **Outer optimization & saved auxiliary parameter:** Every `h_frequency = 500` steps after `learning_starts = 10000`, extracts the 50 quantiles of the initial state $(x_0, 0, 1)$ under the SRM-greedy initial action $a_0^* = \arg\max_a \sum_j \theta_j(x_0, 0, 1, a)\,\bar{\phi}_j$ and appends $\tilde{\theta}_0 \in \mathbb{R}^{50}$ as a row to **`<run_dir>/theta_0_df.pkl`** (`pandas.DataFrame`). At evaluation time, `theta_0 = theta_0_df.iloc[-1].values` and reconstructed `mu` **must** be loaded and frozen for `QNetwork.get_action(obs, mu=mu, theta_0=theta_0)`.
   - **Bit-exact sparse-$\tilde{\mu}$ runner (`src/qrsrm_fast_runner.py`):** Upstream `qrsrm.py` (lines 173–181) materializes a dense `(batch, 21, 50, 50)` tensor even though 49 of the 50 entries in `mu[:-1]` are exact `0.0`. `src/qrsrm_fast_runner.py` restricts the pairwise difference to `nonzero(mu[:-1])` without modifying `upstream/QRSRM/qrsrm.py`, verified bit-for-bit (`max |w_diff| == 0.0`, `max |theta_0_diff| == 0.0`) against unmodified upstream `qrsrm.py`.

### 3.3 Audit of `TradingEnv-v0` Inventory Bounds, Global RNG & `evaluate.py` / `utils.py`
Per Part 3 instructions (*"Audit inventory bounds and global RNG; agree changes with Yu/Jiang. Do not silently change dynamics"*), we record four concrete audit findings without silently modifying upstream dynamics:

1. **Inventory Bounds Audit (`custom_envs.py` lines 20–61):**
   - `TradingEnv` sets `max_q = 5`, `max_u = 2`, `Ndt = 10`, `Nda = 21` ($u_t \in \{-2.0, -1.8, \dots, +2.0\}$) and declares `self.observation_space` with inventory bounds `[-5, +5]`.
   - **Finding:** `TradingEnv.step()` (line 60) executes `self._agent_inventory += action_value` **with no clipping or action masking**. Across 10 steps, inventory $q_t$ can reach $[-20, +20]$, exceeding `observation_space` bounds `[-5, 5]`; inventory risk is penalized only at maturity $t = 10$ via $-\psi q_T^2$ ($\psi = 0.5$).
   - **Agreement / Action:** Original unclipped dynamics are preserved for primary comparison so training and evaluation match Moghimi & Ku (2025) Table 2; `src/run_evaluation.py` explicitly logs `inv_violation_ep_rate` ($\mathbb{P}(\max_t |q_t| > 5)$), `inv_violation_step_rate`, `mean_max_abs_q`, and `max_abs_q` for Yu & Jiang's stress analysis.
2. **Global RNG Audit (`custom_envs.py` lines 54, 76–96 & `qr*.py`):**
   - **Finding A (Environment):** `TradingEnv.reset(seed=seed)` calls `super().reset(seed=seed)`, seeding Gymnasium's per-instance `self.np_random`, **but `TradingEnv.step()` line 54 calls the global legacy singleton `np.random.normal()` instead of `self.np_random.normal()`**.
   - **Finding B (Training):** During training, global `np.random` is shared between `TradingEnv.step()`'s OU shocks and `stable_baselines3` `ReplayBuffer.sample()`, while Python `random` drives $\epsilon$-greedy coin flips and `action_space.seed(seed)` drives random actions. Additionally, `qrcvar.py` (lines 330, 349) calls `envs.reset(seed=args.seed)` every `b_frequency = 500` steps after `learning_starts = 10000`. All training RNG behavior is preserved unmodified.
   - **Finding C (Evaluation & CRN Coupling):** In upstream `utils.py` (`run_simulation*`), `np.random.seed(seed)` is reset per model. Because `random_reset=False` consumes zero `np.random` draws in `reset()` and each 10-step episode consumes exactly 10 `np.random.normal()` draws, drawing `Z = np.random.RandomState(42).normal(size=(10000, 10))` reproduces unmodified `evaluate.py --seed 42` **episode-for-episode to machine precision (`max |mean_diff| = 0.000e+00`)**, while drawing jump uniforms `U` from an independent `np.random.Generator(np.random.PCG64(42))` prevents Bernoulli jump draws from desynchronizing Gaussian innovations $Z_{e,t}$ across `normal`, `high_vol`, and `jump` scenarios!
3. **Upstream `utils.py` / `evaluate.py` Bugs Documented for Team Handoff:**
   - `utils.py` line 74 (`run_tc_simulation_from_dir`) hardcodes `risk_measure = "CVaR" # args["risk_measure"]` (do not use `run_tc_simulation_from_dir` for WSCVaR; use `src/checkpoint_loader.py`).
   - `evaluate.py` omits `CVaR_0.05`, loss probability $\mathbb{P}(G < 0)$, and the 50/50 `WSCVaR` common score (`0.5*CVaR_0.20 + 0.5*Mean`), and `utils.py` lacks `map_location="cpu"` on `torch.load`. Our `src/checkpoint_loader.py`, `src/risk_metrics.py`, and `src/run_evaluation.py` handle all of these cleanly while remaining 100% compatible with upstream `evaluate.py`.
4. **Alignment with Risk Evaluation Specification (Jiang — `src/risk_metrics.py`):**
   - **Cumulative Discounted Reward $G$ vs. Undiscounted Trading P&L:** All primary and secondary risk metrics are computed consistently on cumulative discounted reward $G = \sum_{t=0}^{9} \gamma^t r_t$ ($\gamma = 0.99$), matching the Bellman optimization target of `QR-DQN`, `QR-CVaR`, and `QR-SRM`. Because $\gamma = 0.99 < 1$ weights early trade cashflows slightly more than maturity liquidation at $t = 9$, undiscounted trading P&L ($\sum_{t=0}^{9} r_t$) differs slightly from $G$; both `undiscounted_pnl_*` and `discount_gap_G_minus_pnl_mean` are exported alongside $G$ in `experiments/metrics/*.csv` so the two quantities are explicitly distinguished.
   - **Lower-Tail $\text{CVaR}_\alpha(G)$ with Fractional Boundary Weighting:** Implemented in `src/risk_metrics.py` (`empirical_cvar_lower_tail`) as the exact quantile integral $\text{CVaR}_\alpha(G) = \frac{1}{\alpha}\int_0^\alpha \hat{F}_G^{-1}(u)\,du = \frac{1}{\alpha N}\bigl(\sum_{i=0}^{\lfloor \alpha N\rfloor - 1} G_{(i)} + (\alpha N - \lfloor \alpha N\rfloor) G_{(\lfloor \alpha N\rfloor)}\bigr)$ (**higher / less negative is better**).
   - **Across-Seed Uncertainty (Never Pooling Episodes as Runs):** All summary tables (`baseline_normal_summary.csv`, `protocol_v2_summary.csv`) and Figure 3 report across-seed Mean, across-seed SD (`ddof = 1` across `seeds = 1, 2, 3`), and `[min, max]` seed range; the `10,000` Common-Random-Numbers episodes per seed are shared test paths used to estimate each policy's return distribution (including within-seed dispersion $\text{SD}_{\text{ep}}(G)$) and are never treated as independent training runs.
   - **Drawdown Omission Criterion:** `TradingEnv-v0` specifies no initial positive capital endowment $W_0 > 0$ and defines intermediate rewards ($t = 0,\dots,8$) as raw trade cashflows $r_t = -a_t P_t - \varphi a_t^2$ rather than mark-to-market equity changes (settling inventory mark-to-market and terminal penalty $+q_{10} P_{10} - \psi q_{10}^2$ only at $t = 9$). Because no consistent positive wealth path exists, maximum drawdown is omitted per Jiang's risk-evaluation specification.

---

## 4. Reproducible Commands (Setup, Smoke Test, 500k Training, Loader & Evaluation)

All commands are run from the repository root (`MH6832-Group21-Part3-Wang/`):

```powershell
# 1. Create isolated Python 3.10 virtual environment & install locked dependencies
python -m venv .venv
.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements-lock.txt

# 2. Verify environment & upstream CLI help
.venv\Scripts\python.exe -c "import torch, gymnasium, stable_baselines3, numpy, pandas, tensorboard; print('OK', torch.__version__, gymnasium.__version__)"
.venv\Scripts\python.exe upstream\QRSRM\train.py --help
.venv\Scripts\python.exe upstream\QRSRM\evaluate.py --help

# 3. Smoke-test all 3 algorithms (12,000 steps, seed=1), verify bit-exact qrsrm runner & checkpoint loader
.venv\Scripts\python.exe src\run_training.py --mode smoke --workers 4
.venv\Scripts\python.exe src\run_evaluation.py --mode smoke --episodes 500 --check-steps 50 --run-upstream-cli

# 4. Full normal-regime training (sigma=1.0 only): 3 models x 3 seeds (1,2,3) x 500,000 steps = 9 runs
.venv\Scripts\python.exe src\run_training.py --mode main --workers 9

# 5. Inspect any saved checkpoint & frozen static-risk auxiliary parameter via loader
.venv\Scripts\python.exe src\checkpoint_loader.py --run-dir <path_from_checkpoint_manifest>

# 6. Run baseline (eval_seed=42, 10,000 episodes + upstream evaluate.py parity check) & Protocol v2 evaluation + plots
.venv\Scripts\python.exe src\run_evaluation.py --mode main --episodes 10000 --check-steps 200 --run-upstream-cli
.venv\Scripts\python.exe src\generate_plots.py
```

---

## 5. Smoke-Test Verification Summary (`experiments/metrics/smoke_verification.json`)

Before launching the 500k-step training runs, all three algorithms were smoke-tested at `12,000` steps (`learning_starts = 10,000` + `2,000` learning steps, `seed = 1`):

- **`qrdqn` (`seed=1`, `12,000` steps):** Exited `0`; `checkpoint_loader.py` verified `gamma=0.99`, `n_quantiles=50`, `lr=2.5e-4`, `obs_dim=3`.
- **`qrcvar` (`seed=1`, `12,000` steps, `alpha=0.2`):** Exited `0`; `b_0_df.pkl` recorded 3 outer grid updates; `checkpoint_loader.py` verified `gamma=0.99`, `obs_dim=4`.
- **`qrsrm` (`seed=1`, `12,000` steps, `WSCVaR`, `alphas=0.2,1.0`, `weights=0.5,0.5`):** Exited `0`; `theta_0_df.pkl` recorded 3 outer closed-form updates; `mu` verified non-zero at indices `[10, 50]` with weights `[2.5, 0.5]`; bit-exact comparison against unmodified `upstream/QRSRM/qrsrm.py` confirmed `max_abs_weight_diff = 0.0` and `max_abs_theta0_diff = 0.0`.
- **Evaluator Parity Check (`eval_seed=42`, `500` episodes):** Step-by-step wrapper equivalence check confirmed `max |G_vec - G_upstream_env| <= 2.84e-14`, and comparison against unmodified `upstream/QRSRM/evaluate.py --seed 42` confirmed `max |mean_diff| = 0.000e+00`.
