# Part 3 — Upstream Audit, Reproducible 500k-Step Training & Normal-Regime Baseline (Wang Zhenyu)

- **Author:** Wang Zhenyu (MH6832 Group 21)
- **Assigned Scope:** Issue **#4 (Dec 13)** — Upstream QRSRM Verification, Environment/RNG/Inventory Audit & Smoke Testing; Issue **#5 (Dec 15)** — Multi-Seed 500k-Step Normal-Regime Training, Frozen Checkpoint Manifest/Loader, Baseline Metrics & Actual Training Plots
- **Protocol Alignment:** *Proposed protocol v2 — 13 December 2026* (`research/experiment_protocol_v2.md`)
- **Upstream Codebase:** `https://github.com/MehrdadMoghimi/QRSRM` pinned at commit SHA `ed267453bc326f0ff79f4a530480ffc6232906ba`

---

## 3.1 Upstream Pinning, License Verification & Isolated Environment

To guarantee strict scientific reproducibility before training or stress evaluation, we pinned the upstream repository `MehrdadMoghimi/QRSRM` at commit SHA `ed267453bc326f0ff79f4a530480ffc6232906ba` (timestamp `2025-12-29 20:17:34`) and vendored all twelve files unmodified under `upstream/QRSRM/` (file-level SHA-256 checksums recorded in `src/setup.md`). Auditing licensing provenance confirmed that `upstream/QRSRM/README.md` (line 316) declares `[MIT License](LICENSE)` and that all four single-file algorithm scripts (`qrdqn.py`, `qrcvar.py`, `qricvar.py`, `qrsrm.py`) derive from CleanRL's MIT-licensed `c51.py`; however, the standalone `LICENSE` text file itself is absent from the upstream commit tree. Full attribution is preserved and zero modifications were made to `upstream/QRSRM/`.

All runs were executed in an isolated **CPython `3.10.22`** virtual environment (`Windows-10-10.0.26200-SP0`, 18 logical CPU cores, deterministic CPU execution) with exact package versions locked in `requirements-lock.txt`: `torch==2.5.1+cpu`, `gymnasium==0.29.0`, `stable-baselines3==2.3.2`, `numpy==1.26.4`, `pandas==2.2.3`, `tensorboard==2.18.0`, `matplotlib==3.9.4`, `seaborn==0.13.2`, and `tqdm==4.67.1`. Large binary artifacts (`checkpoints/`, `*.cleanrl_model`, `*.pkl`, `events.out.tfevents.*`) are excluded from Git via `.gitignore` for external shared storage, and no secrets or credentials exist anywhere in the workspace.

---

## 3.2 Algorithmic Architectures, Static-Risk Augmentation & Non-Isolation Caveat

All three evaluated models estimate action-conditioned return distributions on `TradingEnv-v0` ($|\mathcal{A}| = 21$ discrete trade sizes $a_t \in \{-2.0, -1.8, \dots, +2.0\}$ over $N_{dt} = 10$ periods) using $N = 50$ fixed quantile midpoints $\hat{\tau}_i = (2i - 1)/(2N)$ trained via the quantile Huber loss ($\kappa = 1.0$, batch size `256`, replay buffer `10,000`, `learning_starts = 10,000`, `train_frequency = 10`, target network sync every `500` steps). However, optimizing a *static* episode-level risk functional $\rho(G^\pi)$ over $G^\pi = \sum_{t=0}^{9} \gamma^t R_t$ requires distinct state-augmentation and outer-optimization mechanisms across the three algorithms:

1. **`QR-DQN` (`qrdqn.py` — Risk-Neutral $\mathbb{E}[G^\pi]$):** Operates directly on the 3D Markov state $X_t = (P_t, q_t, t) \in \mathbb{R}^3$ and selects greedy actions via $\arg\max_a \frac{1}{N}\sum_{j=1}^N \theta_j(X_t, a)$ in $\mathcal{O}(|\mathcal{A}|N)$ operations, saving only `qrdqn.cleanrl_model`.
2. **`QR-CVaR` (`qrcvar.py --alpha 0.2` — Static $\text{CVaR}_{0.20}(G^\pi)$):** Adopts the Rockafellar–Uryasev variational representation $\max_{b \in \mathbb{R}}\{b + \frac{1}{\alpha}\max_\pi \mathbb{E}[(G^\pi - b)^-]\}$. `BAwareObservation` augments observations to 4D $(P_t, q_t, t, b_t) \in \mathbb{R}^4$ with recursion $b_{t+1} = (b_t - r_t)/\gamma$ and greedy rule $\arg\min_a \frac{1}{N}\sum_{j=1}^N \max(0, b_t - \theta_j(X_t, b_t, a))$. Every `b_frequency = 500` steps after `learning_starts`, $b_0$ is updated over a 4,001-point grid `np.linspace(-10.0, 10.0, 4001)` and persisted to **`b_0_df.pkl`**.
3. **`QR-SRM` (`qrsrm.py --risk-measure WSCVaR --alphas 0.2,1.0 --weights 0.5,0.5` — Static 50/50 Mixture $0.5\,\text{CVaR}_{0.20}(G^\pi) + 0.5\,\mathbb{E}[G^\pi]$):** Uses Kusuoka/supremum duality $\sup_{h \in \mathcal{H}}\{\mathbb{E}[h(G^\pi)] + \int_0^1 \hat{h}(\phi(u))\,du\}$. `SCAwareObservation` augments observations to 5D $(P_t, q_t, t, s_t, c_t) \in \mathbb{R}^5$ tracking cumulative discounted reward $s_{t+1} = s_t + c_t r_t$ ($s_0=0$) and discount factor $c_{t+1} = \gamma c_t$ ($c_0=1$). Every `h_frequency = 500` steps, the closed-form outer step extracts the 50 initial-state quantiles $\tilde{\theta}_0 \in \mathbb{R}^{50}$ under the SRM-optimal initial action and appends them to **`theta_0_df.pkl`**. For our 50/50 spectrum on $N=50$ quantiles, `calculate_mu_function` produces a 51-element weight vector `mu` with exactly two non-zero entries: `mu[10] = 2.5` ($0.5/0.2$ at $\tau_{10} = 0.20$) and `mu[50] = 0.5` (expectation weight).

> **Architectural Audit & Causal Attribution Caveat:** Inspecting the source code revealed that all upstream scripts actually use **4 hidden layers $\times$ 64 `SiLU` units** (contrasting with Paper Appendix K's prose description of *"three hidden layers, each with 128 neurons"*). Furthermore, as required by Protocol v2, we make **no claims of pure causal risk-objective isolation**: performance differences across `QR-DQN`, `QR-CVaR`, and `QR-SRM` jointly reflect their target risk objectives, input state dimensionalities (`3D` vs `4D` vs `5D`), and outer optimization dynamics (`b_0` grid search vs closed-form $\tilde{\theta}_0$ iteration).

---

## 3.3 Hyperparameter Resolution, Inventory-Bound Audit & Global-RNG Audit

Inspecting `train.py`, `evaluate.py`, `custom_envs.py`, and `utils.py` uncovered critical discrepancies and environment behaviors that were explicitly resolved and logged without silently altering dynamics:

- **Hyperparameter Overrides (`experiments/training_config.json`):**
  1. *Learning rate:* Paper Table 6 specifies `2.5e-4`, whereas `README.md` and `train.py` default to `3e-4`. We explicitly pass `--learning-rate 0.00025` across all models (noting that all upstream scripts also apply `ExponentialLR(gamma=0.999)` every `500` steps after step `10,000`).
  2. *Discount factor $\gamma$:* While `train.py` defaults to `--gamma 0.99`, direct script execution (`qrdqn.py`, `qrcvar.py`, `qrsrm.py`) defaults to `--gamma 1.0`. We explicitly pass `--gamma 0.99` everywhere and assert `ckpt.gamma == 0.99` on load.
  3. *Baseline OU volatility:* `TradingEnv` in `custom_envs.py` defines `"sigma": 1` (with `# 0.2` commented out), $\kappa = 2$, $\theta = 1$, $T = 1$, $N_{dt} = 10$ ($dt = 0.1$), yielding single-step normal innovation standard deviation $\eta_0 = \sqrt{(1 - e^{-0.4})/4} \approx 0.287089$. All models are trained **strictly under normal $\sigma = 1.0$**.
- **Inventory Bounds Audit (Agreed Handoff Note for Yu & Jiang):** `TradingEnv` declares `max_q = 5` and `observation_space` inventory bounds `[-5, +5]`, **but `TradingEnv.step()` (line 60) executes `self._agent_inventory += action_value` with no clipping or action constraint**, penalizing terminal inventory only at $t = 10$ via $-\psi q_T^2$ ($\psi = 0.5$). Per Protocol v2, we **preserve original unclipped inventory dynamics** for primary comparability with Moghimi & Ku (2025) and explicitly log episode and step violation rates ($\lvert q_t \rvert > 5$).
- **Global RNG Audit:** `TradingEnv.reset(seed)` seeds `self.np_random`, yet `TradingEnv.step()` (line 54) draws shocks from the **global legacy singleton `np.random.normal()`**. During training, global `np.random` is shared with `ReplayBuffer.sample()`, and `qrcvar.py` invokes `envs.reset(seed=args.seed)` every `500` steps during $b_0$ updates; these upstream behaviors are kept untouched. During evaluation (`eval_seed = 42`), drawing a single matrix $Z \in \mathbb{R}^{10000 \times 10}$ from `np.random.RandomState(42)` reproduces unmodified `evaluate.py --seed 42` on Normal ($\sigma=1$) to **exact `0.000e+00` mean difference**, while drawing jump uniforms $U \in [0,1]^{10000 \times 10}$ from an independent `PCG64(42)` generator guarantees identical Gaussian innovations and episode IDs (`0..9999`) across all models and stress scenarios.

---

## 3.4 Smoke Testing, Bit-Exact Runner & Checkpoint Loader Verification

Prior to long runs, all three algorithms were smoke-tested for `12,000` steps (`seed = 1`, `2,000` post-warmup steps covering gradient updates, target syncs, and 3 outer `b_0`/`theta_0` updates; recorded in `experiments/metrics/smoke_verification.json`). Because upstream `qrsrm.py` materializes a dense `(batch, 21, 50, 50)` tensor even when 49 of 50 entries in `mu[:-1]` are exact zeros, we verified `src/qrsrm_fast_runner.py` (which indexes `nonzero(mu[:-1])` while leaving `upstream/QRSRM/qrsrm.py` untouched on disk): across `12,000` steps, maximum weight difference and maximum `theta_0` difference against unmodified `qrsrm.py` were both **exact `0.0`**. Round-trip verification with `src/checkpoint_loader.py` confirmed automatic loading and freezing of `*.cleanrl_model` weights alongside `b_0_df.pkl` (`QR-CVaR`) and `theta_0_df.pkl` + reconstructed `mu` (`QR-SRM`).

---

## 3.5 Full 500k-Step Multi-Seed Training & Checkpoint Manifest

The full target budget of **`500,000` steps per model/seed** (`50,000` episodes per run; `9` runs = `4,500,000` steps total across `seeds = 1, 2, 3` under normal $\sigma = 1.0$) was completed cleanly (`status = completed` for all 9 runs). Full logs reside in `experiments/logs/main/`, exact template entries in `experiments/run_manifest.csv`, and extended metadata (including SHA-256 hashes, auxiliary paths, and loader commands) in `experiments/checkpoint_manifest.csv`:

| Algorithm | Seed | Steps | Checkpoint Path (`checkpoints/main/...`) | Frozen Auxiliary File & Final State (`979` Outer Updates) | Log Path | Status |
|---|---:|---:|---|---|---|---|
| `qrdqn` | 1 | 500,000 | `qrdqn/seed1/.../qrdqn.cleanrl_model` | None (risk-neutral $\mathbb{E}[G]$) | `experiments/logs/main/qrdqn_seed1.log` | `completed` |
| `qrdqn` | 2 | 500,000 | `qrdqn/seed2/.../qrdqn.cleanrl_model` | None (risk-neutral $\mathbb{E}[G]$) | `experiments/logs/main/qrdqn_seed2.log` | `completed` |
| `qrdqn` | 3 | 500,000 | `qrdqn/seed3/.../qrdqn.cleanrl_model` | None (risk-neutral $\mathbb{E}[G]$) | `experiments/logs/main/qrdqn_seed3.log` | `completed` |
| `qrcvar` | 1 | 500,000 | `qrcvar/seed1/.../qrcvar.cleanrl_model` | `b_0_df.pkl` ($b_0 = 0.7650$) | `experiments/logs/main/qrcvar_seed1.log` | `completed` |
| `qrcvar` | 2 | 500,000 | `qrcvar/seed2/.../qrcvar.cleanrl_model` | `b_0_df.pkl` ($b_0 = 0.6650$) | `experiments/logs/main/qrcvar_seed2.log` | `completed` |
| `qrcvar` | 3 | 500,000 | `qrcvar/seed3/.../qrcvar.cleanrl_model` | `b_0_df.pkl` ($b_0 = 0.9750$) | `experiments/logs/main/qrcvar_seed3.log` | `completed` |
| `qrsrm` | 1 | 500,000 | `qrsrm/seed1/.../qrsrm.cleanrl_model` | `theta_0_df.pkl` ($\tilde{\theta}_0 \in [0.380, 2.748]$, med $1.559$) | `experiments/logs/main/qrsrm_seed1.log` | `completed` |
| `qrsrm` | 2 | 500,000 | `qrsrm/seed2/.../qrsrm.cleanrl_model` | `theta_0_df.pkl` ($\tilde{\theta}_0 \in [0.566, 2.521]$, med $1.487$) | `experiments/logs/main/qrsrm_seed2.log` | `completed` |
| `qrsrm` | 3 | 500,000 | `qrsrm/seed3/.../qrsrm.cleanrl_model` | `theta_0_df.pkl` ($\tilde{\theta}_0 \in [0.625, 2.798]$, med $1.633$) | `experiments/logs/main/qrsrm_seed3.log` | `completed` |

As shown in Figures 1 and 2 (`experiments/plots/fig1_training_learning_curves.png` and `fig2_outer_auxiliary_convergence.png`), episodic discounted returns increase steadily during the `250,000`-step linear $\epsilon$-decay ($1.0 \to 0.01$) and remain on a stable stationary plateau from `250k` to `500k` steps. Quantile Huber loss stabilizes cleanly across all models, `QR-CVaR`'s outer threshold $b_0$ settles into $[0.665, 0.975]$, and `QR-SRM`'s consecutive outer update MAE $\frac{1}{N}\|\tilde{\theta}_0^{(l)} - \tilde{\theta}_0^{(l-1)}\|_1$ decays below `0.04` (replicating Paper Figure 8c).

![Actual 500k-Step Training Learning Curves](../experiments/plots/fig1_training_learning_curves.png)

![Static-Risk Outer Auxiliary Parameter Convergence](../experiments/plots/fig2_outer_auxiliary_convergence.png)

---

## 3.6 Normal Baseline Metrics (`eval_seed = 42`) & Alignment with Risk Evaluation (Jiang)

All 9 frozen checkpoints were evaluated without tuning on `10,000` shared held-out test paths at `eval_seed = 42` (`experiments/metrics/baseline_normal_summary.csv` and `protocol_v2_27cells.csv`). Step-by-step wrapper verification across 200 episodes per cell (`5,400` episodes in `wrapper_equivalence_audit.csv`) confirmed a maximum return discrepancy of **$7.11 \times 10^{-15}$** against unmodified upstream `TradingEnv` + wrappers.

### Risk-Metric & Statistical Conventions (`src/risk_metrics.py` — Aligned with Jiang)
1. **Cumulative Discounted Reward $G$ vs. Undiscounted Trading P&L:** All primary comparisons consistently evaluate cumulative discounted reward $G = \sum_{t=0}^{9} \gamma^t r_t$ ($\gamma = 0.99$), matching the RL optimization objective and Moghimi & Ku (2025) Table 2. Because $\gamma^9 = 0.99^9 \approx 0.9135$ discounts maturity settlement ($+q_{10} P_{10} - \psi q_{10}^2$) relative to early trade cashflows, $G$ differs slightly from undiscounted trading P&L $\sum_{t=0}^{9} r_t$ ($\mathbb{E}[G - \text{P\&L}] \approx +0.06$ to $+0.10$ in Normal conditions); both are reported explicitly below to prevent metric conflation.
2. **Lower-Tail $\text{CVaR}_\alpha(G)$ with Fractional Boundary Weighting:** Defined as $\text{CVaR}_\alpha(G) = \frac{1}{\alpha}\int_0^\alpha F_G^{-1}(u)\,du$ (**higher / less negative is better**) and estimated via exact fractional boundary weighting $\frac{1}{\alpha N}\bigl(\sum_{i=0}^{\lfloor \alpha N\rfloor - 1} G_{(i)} + (\alpha N - \lfloor \alpha N\rfloor) G_{(\lfloor \alpha N\rfloor)}\bigr)$ at $\alpha = 0.20$ and $\alpha = 0.05$, alongside common score $0.5\,\mathbb{E}[G] + 0.5\,\text{CVaR}_{0.20}(G)$, within-seed episode standard deviation $\text{SD}(G)$, and loss probability $\mathbb{P}(G < 0)$.
3. **Across-Seed Uncertainty Only:** All $\pm$ intervals in summary tables and shaded density bands in Figure 3(a) report **across-seed SD (`ddof = 1`) across the $n = 3$ independent training seeds (`seeds = 1, 2, 3`)** (with full per-seed values and `[min, max]` seed ranges in `baseline_normal_by_seed.csv` and `baseline_normal_summary.csv`). The `10,000` episodes per seed are shared Monte Carlo test paths and are never treated as independent training runs.
4. **Omission of Maximum Drawdown:** `TradingEnv-v0` specifies no initial positive capital endowment $W_0 > 0$ and records intermediate rewards ($t < 9$) as raw trade cashflows $r_t = -a_t P_t - \varphi a_t^2$ rather than mark-to-market wealth increments (crediting inventory value and quadratic penalty $+q_{10}P_{10} - \psi q_{10}^2$ only at $t = 9$). Because no consistent positive wealth path exists, drawdown is omitted per protocol.

### Table 3.1 — Normal Baseline Performance on Cumulative Discounted $G$ vs. Undiscounted P&L ($\sigma = 1.0$, `eval_seed = 42`, Across-Seed Mean ± SD, `n = 3` Seeds)

| Model | Mean $G$ | $\text{CVaR}_{0.20}(G)$ | $\text{CVaR}_{0.05}(G)$ | Common Score $0.5\mathbb{E}+0.5\text{CVaR}_{20}$ | Within-Seed $\text{SD}(G)$ | Loss Prob $\mathbb{P}(G<0)$ | Undisc. P&L Mean ($\text{CVaR}_{0.20}$) | Inv. Viol. $\mathbb{P}(\max_t\lvert q_t\rvert>5)$ | Paper Table 2 Ref ($G$: $\mathbb{E}$, $\text{CVaR}_{0.20}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **QR-DQN** | **1.577 ± 0.023** | -1.403 ± 0.102 | -3.327 ± 0.300 | 0.087 ± 0.044 | 2.028 ± 0.081 | 18.81% ± 0.29% | 1.478 ± 0.048 (-1.803) | 60.79% ± 1.04% | `1.40 ± 0.09`, `-1.76 ± 0.27` |
| **QR-SRM (50/50)** | 1.355 ± 0.030 | -0.749 ± 0.049 | -2.326 ± 0.068 | **0.303 ± 0.033** | 1.479 ± 0.037 | 13.99% ± 1.12% | 1.289 ± 0.048 (-1.043) | 26.17% ± 4.19% | `1.11 ± 0.08`, `-0.68 ± 0.19` ($\vec{\alpha}_3,\vec{w}_3$) |
| **QR-CVaR (0.2)** | 0.721 ± 0.092 | **-0.328 ± 0.070** | **-1.517 ± 0.208** | 0.197 ± 0.013 | **0.732 ± 0.101** | **10.30% ± 0.65%** | 0.659 ± 0.074 (-0.517) | **6.32% ± 3.37%** | `0.64 ± 0.06`, `-0.27 ± 0.03` |

*(Note: Paper Table 2 also reports original `WSCVaR` spectrum 2 with $\vec{\alpha}_2=[0.1,0.6,1.0], \vec{w}_2=[0.2,0.3,0.5]$ at Mean `1.06 ± 0.11`, $\text{CVaR}_{0.20}$ `-0.57 ± 0.14`, which is distinct from our 50/50 configuration $\vec{\alpha}_3=[0.2,1.0], \vec{w}_3=[0.5,0.5]$.)*

![Baseline Return Distributions and Table 2 Frontier](../experiments/plots/fig3_baseline_normal_distributions_and_table2.png)

### Key Baseline Findings & Clean Handoff to Part 4 (Yu — Stress Testing) and Risk Evaluation (Jiang)

1. **Alignment with Moghimi & Ku (2025) Table 2 & Concave Risk–Return Trade-Off:** Each algorithm optimizes its target functional cleanly under Normal ($\sigma = 1.0$) market dynamics (Figure 3). `QR-DQN` maximizes expected discounted profit ($1.577 \pm 0.023$) through aggressive position sizing (turnover $15.31$, breaching the nominal $\lvert q_t\rvert > 5$ observation bound in **$60.8\% \pm 1.0\%$** of episodes), creating a heavy left tail ($\text{CVaR}_{0.20} = -1.403 \pm 0.102$, $\text{CVaR}_{0.05} = -3.327 \pm 0.300$). `QR-CVaR(0.2)` slashes $\text{CVaR}_{0.20}$ loss by **$76.6\%$** (to $-0.328 \pm 0.070$) and reduces inventory bound violations to **$6.3\% \pm 3.4\%$**, but sacrifices **$54.3\%$** of expected return ($0.721 \pm 0.092$) due to ignoring upside quantiles above $\alpha = 0.20$. `QR-SRM(50/50)` captures **$85.9\%$** of `QR-DQN`'s mean return ($1.355 \pm 0.030$) while cutting $\text{CVaR}_{0.20}$ tail loss by **$46.6\%$** ($-0.749 \pm 0.049$), cutting inventory-bound violations to **$26.2\% \pm 4.2\%$**, and achieving the highest 50/50 Common Score (**$0.303 \pm 0.033$**).
2. **Frozen Policy & Interface Handoff for Part 4 Stress Testing (Yu) & Risk Evaluation (Jiang):**
   - **Frozen Checkpoints & Auxiliary State:** All 9 trained checkpoints (`seeds = 1, 2, 3` $\times$ `500,000` steps) and static-risk outer parameters (`b_0_df.pkl` for `QR-CVaR`, `theta_0_df.pkl` and reconstructed sparse `mu` for `QR-SRM`) are frozen without test-time tuning and indexed in `experiments/run_manifest.csv` and `experiments/checkpoint_manifest.csv`.
   - **Loader & Shared Metrics API:** Part 4 stress scripts can load any frozen policy in two lines via `load_checkpoint(run_dir)` (`src/checkpoint_loader.py`) and compute identical discounted-$G$ vs. undiscounted-P&L and fractional-boundary $\text{CVaR}_\alpha$ metrics via `evaluate_return_sample(G, undiscounted_pnl)` (`src/risk_metrics.py`), preserving original unclipped inventory dynamics while logging $\lvert q_t\rvert > 5$ bound violations across Normal, High-Volatility, and Negative-Jump scenarios.
