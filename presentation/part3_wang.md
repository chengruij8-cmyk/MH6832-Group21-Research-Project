# MH6832 Group 21 Presentation — Part 3 (Wang Zhenyu: Slides 7–9)

> **Deck Segment:** Part 3 — Model Architectures, Reproducible Training Setup & Normal-Regime Baseline  
> **Presenter:** Wang Zhenyu (Issues #4 Dec 13 & #5 Dec 15)  
> **Pinned Upstream:** `MehrdadMoghimi/QRSRM` @ `ed267453bc326f0ff79f4a530480ffc6232906ba` | **Protocol:** `experiment_protocol_v2.md`

---

## Slide 7 — Distributional RL Architectures & Static-Risk State Augmentation

### Three Distinct Architectures Optimizing Quantile Return Distributions ($N = 50$ Quantiles)

| Component | **QR-DQN** (`qrdqn.py`) | **QR-CVaR** (`qrcvar.py`) | **QR-SRM** (`qrsrm.py`) |
|---|---|---|---|
| **Target Objective** | Risk-neutral $\mathbb{E}[G^\pi]$ | Static $\text{CVaR}_{0.20}(G^\pi)$ | Static 50/50 WSCVaR: $0.5\,\text{CVaR}_{0.20}(G^\pi) + 0.5\,\mathbb{E}[G^\pi]$ |
| **Input State Vector** | $X_t = (P_t, q_t, t) \in \mathbb{R}^3$ | $(X_t, b_t) \in \mathbb{R}^4$ (`BAwareObservation`) | $(X_t, s_t, c_t) \in \mathbb{R}^5$ (`SCAwareObservation`) |
| **State Recursion** | Markov in base state $X_t$ | $b_0 = b^*,\; b_{t+1} = \dfrac{b_t - r_t}{\gamma}$ | $s_0 = 0,\; c_0 = 1,\; s_{t+1} = s_t + c_t r_t,\; c_{t+1} = \gamma c_t$ |
| **Backbone & Output** | 4 hidden layers $\times$ 64 `SiLU` $\to 21 \times 50$ | 4 hidden layers $\times$ 64 `SiLU` $\to 21 \times 50$ | 4 hidden layers $\times$ 64 `SiLU` $\to 21 \times 50$ |
| **Outer Auxiliary Param** | None | Scalar $b_0 \in [-10, 10]$ (4,001-pt grid, every 500 steps $\to$ `b_0_df.pkl`) | Initial-state quantile vector $\tilde{\theta}_0 \in \mathbb{R}^{50}$ (closed-form every 500 steps $\to$ `theta_0_df.pkl`) |
| **Greedy Action Cost** | $\mathcal{O}(\lvert\mathcal{A}\rvert N)$: $\arg\max_a \bar{\theta}(X_t, a)$ | $\mathcal{O}(\lvert\mathcal{A}\rvert N)$: $\arg\min_a \frac{1}{N}\sum_j (b_t - \theta_j)_+$ | $\mathcal{O}(\lvert\mathcal{A}\rvert N^2)$ dense / $\mathcal{O}(\lvert\mathcal{A}\rvert \lvert\text{supp}(\tilde{\mu})\rvert N)$ sparse |

- **Inner Loss (Shared):** Quantile Huber regression ($\kappa = 1.0$) at midpoints $\hat{\tau}_i = \frac{2i-1}{2N}$ ($i=1,\dots,50$).
- **Code-vs-Paper Audit Note:** Upstream implements **4 $\times$ 64 `SiLU` layers** across all scripts (whereas Paper Appendix K states 3 $\times$ 128); preserved unmodified.
- **Methodological Caveat (Protocol v2):** Because state dimensions (`3D` vs `4D` vs `5D`), outer update rules (grid search vs closed-form quantile update), and greedy operators differ simultaneously, comparisons reflect **end-to-end algorithm designs** rather than pure causal isolation of the risk objective alone.

> **Speaker Notes (Slide 7):**  
> Slide 7 contrasts the three distributional RL architectures we deploy on the 21-action Ornstein–Uhlenbeck mean-reversion trading task. All three share the same 4-by-64 SiLU MLP backbone—notably different from the 3-by-128 prose description in Appendix K—and output 50 return quantiles per action. Crucially, optimizing a *static* episode-level coherent risk measure breaks standard Markovianity in the base state $(P_t, q_t, t)$. QR-CVaR augments the state to 4 dimensions with a running shortfall threshold $b_t$ updated via a 4,001-point outer grid search, whereas QR-SRM augments the state to 5 dimensions with accumulated discounted reward $s_t$ and discount factor $c_t = \gamma^t$, updating the 50 initial-state quantiles $\tilde{\theta}_0$ in closed form every 500 steps. For our 50/50 Mean–CVaR spectrum, the discretized measure $\tilde{\mu}$ has only two non-zero weights ($\tilde{\mu}_{10}=2.5$ at the $\alpha=0.20$ kink and $\tilde{\mu}_{50}=0.5$ on the mean). Because state augmentation and outer solvers differ across models, we evaluate them as distinct algorithmic packages without claiming pure causal isolation of the risk functional.

---

## Slide 8 — Reproducible Training Setup, Code Audit & Smoke Verification

### Pinned Upstream, Hyperparameter Resolution & Environment Audit (`src/setup.md`)

- **Upstream Provenance & Hygiene:**
  - Pinned `MehrdadMoghimi/QRSRM` @ SHA `ed267453bc326f0ff79f4a530480ffc6232906ba` (unmodified in `upstream/QRSRM/`; MIT declared in `README.md`, missing standalone `LICENSE` documented).
  - Isolated **CPython `3.10.22`** environment (`torch==2.5.1+cpu`, `gymnasium==0.29.0`, `stable-baselines3==2.3.2`, `numpy==1.26.4`; locked in `requirements-lock.txt`).
  - Checkpoints stored outside Git (`checkpoints/`); full paths, SHA-256 hashes, risk parameters & `src/checkpoint_loader.py` commands tracked in `experiments/checkpoint_manifest.csv`.

- **Protocol v2 Training Configuration (`experiments/training_config.json`):**
  - **Regime & Budget:** Train **only** in Normal OU regime ($\sigma = 1.0, \kappa = 2.0, \theta = 1.0, N_{dt} = 10, dt = 0.1, \varphi = 0.005, \psi = 0.5$); **3 models $\times$ 3 seeds (`1, 2, 3`) $\times$ `500,000` steps** (`4.5M` steps total).
  - **Explicit Overrides:** `--learning-rate 0.00025` (Paper Table 6 `2.5e-4` vs CLI default `3e-4`, with `ExponentialLR(0.999)` every 500 steps), `--gamma 0.99` (overrides direct-script default `1.0`), `--n-quantiles 50`, `--batch-size 256`, `buffer_size = 10,000`, $\epsilon: 1.0 \to 0.01$ over first `250k` steps.

- **Dynamics & RNG Audit (Agreed for Handoff to Yu & Jiang — Zero Silent Changes):**
  1. **Unclipped Inventory:** `TradingEnv` declares Box `[-5, 5]` (`max_q = 5`), but `step()` executes `q_{t+1} = q_t + a_t` without clipping (`|q_t|` can reach `20`). Original dynamics preserved; violations (`|q_t| > 5`) explicitly logged.
  2. **Global RNG Coupling:** `TradingEnv.step()` calls global `np.random.normal()` (ignoring `self.np_random`). At evaluation (`eval_seed = 42`, `10,000` episodes), pre-drawn CRN shocks `Z ~ RandomState(42)` + independent jump uniforms `U ~ PCG64(42)` match unmodified `evaluate.py --seed 42` to **`0.000e+00`** mean diff and **`<= 7.11e-15`** step-by-step wrapper diff.
  3. **Frozen Loader & Jiang Risk-Metric Alignment (`src/risk_metrics.py`):** All primary comparisons use **cumulative discounted reward $G = \sum_{t=0}^9 0.99^t r_t$** (explicitly distinguished from undiscounted trading P&L $\sum_{t=0}^9 r_t$), lower-tail $\text{CVaR}_\alpha(G) = \frac{1}{\alpha}\int_0^\alpha \hat{F}_G^{-1}(u)\,du$ (**higher is better**, with exact fractional boundary weighting), across-seed uncertainty ($n=3$ seeds; episodes never pooled as training runs), and omit drawdown because `TradingEnv-v0` records raw trade cashflows with zero initial capital $W_0$ rather than a consistent positive wealth path.

> **Speaker Notes (Slide 8):**  
> Slide 8 summarizes our engineering audit and training protocol before handing frozen checkpoints to Yu and Jiang. First, we pinned upstream commit `ed267453` unmodified in an isolated Python 3.10.22 environment and resolved two dangerous CLI defaults: upstream scripts default to learning rate `3e-4` and `gamma = 1.0`, so we explicitly enforce Paper Table 6's `2.5e-4` and `gamma = 0.99` across all 9 runs—achieving the full target budget of 500,000 steps per seed across seeds 1, 2, and 3 in normal `sigma = 1` conditions only. Second, auditing `custom_envs.py` revealed two crucial behaviors we preserved without silent changes: inventory $q_t$ is never clipped to the declared `[-5, 5]` Box bounds, and price transitions draw from legacy global `np.random.normal()`. By pre-drawing Gaussian innovations from `RandomState(42)` and jump uniforms from an independent `PCG64(42)` stream, our evaluator reproduces upstream `evaluate.py --seed 42` to exact zero mean discrepancy while keeping identical episode IDs across stress regimes.

---

## Slide 9 — 500k-Step Training Convergence & Normal Baseline (`eval_seed = 42`)

### Actual Learning Curves & Frozen In-Distribution Performance (`3 Seeds × 10,000 Episodes`)

![Training Curves](../experiments/plots/fig1_training_learning_curves.png)

![Baseline Return Distributions vs Paper Table 2](../experiments/plots/fig3_baseline_normal_distributions_and_table2.png)

| Model (Normal $\sigma=1$, `500k` steps, Seeds `1–3`) | Mean $G$ | $\text{CVaR}_{0.20}(G)$ | $\text{CVaR}_{0.05}(G)$ | Common Score $0.5\mathbb{E}+0.5\text{CVaR}_{20}$ | Within-Seed $\text{SD}(G)$ | Loss Prob $\mathbb{P}(G<0)$ | Undisc. P&L Mean | Inv. Viol. $\mathbb{P}(\max_t\lvert q_t\rvert>5)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **QR-DQN** (Risk-Neutral) | **1.58 ± 0.02** | -1.40 ± 0.10 | -3.33 ± 0.30 | 0.09 ± 0.04 | 2.03 ± 0.08 | 18.8% ± 0.3% | 1.48 ± 0.05 | 60.8% ± 1.0% |
| **QR-SRM** ($0.5\text{CVaR}_{0.20}+0.5\mathbb{E}$) | 1.35 ± 0.03 | -0.75 ± 0.05 | -2.33 ± 0.07 | **0.30 ± 0.03** | 1.48 ± 0.04 | 14.0% ± 1.1% | 1.29 ± 0.05 | 26.2% ± 4.2% |
| **QR-CVaR** ($\alpha=0.20$) | 0.72 ± 0.09 | **-0.33 ± 0.07** | **-1.52 ± 0.21** | 0.20 ± 0.01 | **0.73 ± 0.10** | **10.3% ± 0.7%** | 0.66 ± 0.07 | **6.3% ± 3.4%** |

*All $\pm$ values denote **across-seed SD ($n=3$ independent training seeds, `ddof=1`)** on identical `10,000` `eval_seed=42` paths. Paper Table 2 references on $G$: `QR-DQN` $(1.40\pm 0.09, -1.76\pm 0.27)$; `QR-CVaR(0.2)` $(0.64\pm 0.06, -0.27\pm 0.03)$; `QR-SRM` 50/50 $\vec{\alpha}_3,\vec{w}_3$ $(1.11\pm 0.08, -0.68\pm 0.19)$; original spectrum 2 $\vec{\alpha}_2,\vec{w}_2$ $(1.06\pm 0.11, -0.57\pm 0.14)$.*

- **Clean Convergence:** All 9 runs plateau cleanly after $\epsilon$ reaches `0.01` at `250k` steps (`979` outer updates of $b_0 \in [0.665, 0.975]$ and $\tilde{\theta}_0$ with MAE $\to 0.03$).
- **Baseline Takeaway:** **QR-SRM (50/50)** retains **85.9%** of QR-DQN's mean return while cutting $\text{CVaR}_{0.20}$ tail loss by **46.6%**, cutting inventory-bound violations by **56.9%**, and achieving the highest 50/50 Common Score (**`0.303 ± 0.033`**) — providing verified, frozen checkpoints ready for OOD volatility and jump stress testing.

> **Speaker Notes (Slide 9):**  
> Slide 9 presents our actual 500k-step training curves and frozen baseline evaluation on 10,000 independent episodes at seed 42. Across all three algorithms and seeds, discounted returns rise smoothly during the 250k-step exploration decay and lock into a tight stationary plateau from 250k to 500k steps with very small across-seed standard deviation. On the Normal baseline, our reproduction matches the exact risk-return ordering of Moghimi and Ku's Table 2: QR-DQN achieves the highest mean return at 1.58 but suffers heavy left-tail drawdowns ($\text{CVaR}_{0.20} = -1.40$) and breaches the nominal `max_q = 5` inventory bound in 60.8% of episodes. Pure QR-CVaR compresses $\text{CVaR}_{0.20}$ to `-0.33` and cuts inventory violations to 6.3%, but gives up more than half of expected profit due to tail-only conservatism. Our 50/50 QR-SRM model achieves a strongly concave trade-off—retaining 86% of QR-DQN's expected return while cutting $\text{CVaR}_{0.20}$ loss nearly in half and topping the 50/50 common score at 0.30. All 9 checkpoints and frozen auxiliary parameters are now locked for our out-of-distribution market-stress experiments.
