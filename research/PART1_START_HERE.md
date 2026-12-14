# Yin — Part 1 starter
Read paper sections 1–5, 6.2, Table 2, Appendix J.2/K. Source https://proceedings.mlr.press/v267/moghimi25a.html.
1. Explain risk-neutral expected reward vs lower-tail CVaR vs SRM (normalized nonincreasing quantile weights).
2. Explain static risk objective, augmented state (X,S,C), inner policy/distribution learning and outer auxiliary update. Verify theorem assumptions; do not claim global optimality for general SRM.
3. Summarize original trading experiment and limitations; distinguish paper findings from our stress extension.
Deliver: update research/paper_review.md with page/equation references; create presentation/part1_yin.md and report/part1_yin.md. Slides 1 title/motivation, 2 risk spectra, 3 algorithm contribution/limitations. 3 minutes. Issue #1 due Dec 14. Hand off verified claims to Jiang.






## Explain risk-neutral expected reward vs lower-tail CVaR vs SRM (normalized nonincreasing quantile weights).
### Risk-neutral expected reward
The risk-neutral objective is to maximize the expected value of the discounted return $G^\pi$ over the entire period:

$$\mathbb{E}[G^\pi] = \int_0^1 F_{G^\pi}^{-1}(u)\,\mathrm{d}u$$

From a quantile perspective, it assigns the same weight to all quantile positions $u \in [0, 1]$, corresponding to the risk spectrum in $\mathrm{SRM}$:

$$\phi(u) = 1$$

This does not mean that every return outcome is equally likely, but rather that the evaluation does not place additional emphasis on low-return quantiles: both good and bad outcomes influence decision-making through their contribution to the average return. Therefore, even if a strategy occasionally produces very poor returns, it may still outperform a more stable strategy as long as its average return is sufficiently high. Under the notation used in the paper, the risk-neutral objective is also equivalent to $\mathrm{CVaR}_1(G^\pi) = \mathbb{E}[G^\pi]$.


### Lower-tail CVaR
Under the return-maximization framework of this paper, $\mathrm{CVaR}_\alpha$ refers to the average of the outcomes corresponding to the lowest $\alpha$ proportion of the return distribution:

$$\mathrm{CVaR}_\alpha(G^\pi) = \frac{1}{\alpha}\int_0^\alpha F_{G^\pi}^{-1}(u)\,\mathrm{d}u, \qquad \phi_\alpha(u) = \frac{1}{\alpha}\mathbf{1}_{[0,\alpha]}(u)$$

For example, $\mathrm{CVaR}_{0.2}$ is the average of the lowest $20\%$ of returns, not the $20\text{th}$ percentile return itself. Unlike expected return, $\mathrm{CVaR}$ focuses its evaluation on the lower tail: the smaller $\alpha$ is, the more the objective emphasizes the worst portion of the outcomes; when $\alpha = 1$, it degenerates into expected return. Because returns above the lower tail range (for $\alpha < 1$) do not directly contribute to this $\mathrm{CVaR}$ value, optimizing solely for lower-tail $\mathrm{CVaR}$ can sometimes overlook the better outcomes in the distribution.

### Spectral Risk Measure (SRM)
$\mathrm{SRM}$ generalizes the two objectives mentioned above to a weighted evaluation of the entire return distribution:

$$\mathrm{SRM}_\phi(G^\pi) = \int_0^1 F_{G^\pi}^{-1}(u)\phi(u)\,\mathrm{d}u$$

where the risk spectrum $\phi : [0, 1] \to \mathbb{R}_+$ is a non-increasing function and satisfies the normalization condition

$$\int_0^1 \phi(u)\,\mathrm{d}u = 1$$

The risk spectrum determines the relative weights of different percentiles in the objective; in accordance with the return-maximization convention used in this paper, a non-increasing $\phi$ assigns higher relative weights to percentiles with lower returns. $\mathrm{CVaR}$ is a special case of $\mathrm{SRM}$, and a weighted combination of a finite number of $\mathrm{CVaR}\text{s}$ is also an $\mathrm{SRM}$:

$$\mathrm{SRM}(G^\pi) = \sum_i w_i\,\mathrm{CVaR}_{\alpha_i}(G^\pi), \qquad w_i \ge 0,\quad \sum_i w_i = 1$$

Therefore, $\mathrm{SRM}$ can emphasize only poor returns, or it can assign weights to a broader range of return distributions (such as $\mathrm{CVaR}_1$, which corresponds to expected return) while prioritizing the lower tail. It should be noted that the specific risk preference of $\mathrm{SRM}$ depends on the chosen $\phi$ or weights $w_i$: $\mathrm{SRM}$ itself does not guarantee that high returns will be taken into account.

### Comparison
Expected return, lower-tail CVaR, and SRM are not simply different descriptions of the same strategy; rather, they are distinct optimization objectives that may lead to the selection of different strategies.

| Objective | Corresponding Percentile Weight | Key Considerations | Possible Trade-offs in Strategy |
| :--- | :--- | :--- | :--- |
| E[G] | (u)=1, All percentile positions have the same weight | Average return | Willingness to accept poorer results in exchange for a higher average return |
| CVaR(G) | Weigh only the lowest α percentiles | Low-tail, poor results | Places greater emphasis on worst-case scenarios, but may overlook returns outside the low tail |
| SRM(G) | Determined by a non-increasing and normalized ϕ | Overall risk appetite defined by the spectral function | Allows for flexible adjustment between the weighting of the lower tail and the contributions of other quantiles |


## Explain static risk objective, augmented state (X,S,C), inner policy/distribution learning and outer auxiliary update. Verify theorem assumptions; do not claim global optimality for general SRM.
### static risk objective
The paper optimizes a static risk objective over the total episode reward:

$$\max_{\pi \in \Pi} \mathrm{SRM}_\phi(G^\pi), \qquad G^\pi = \sum_{t=0}^\infty \gamma^t R_t$$

Here, “static” means first considering the total return $G^\pi$ generated by the policy $\pi$, and then applying $\mathrm{SRM}$ once to its distribution; this differs from applying the same fixed risk measure to future returns at every time step. The authors use the variational formulation of $\mathrm{SRM}$ to express the objective as

$$\max_{\pi \in \Pi} \mathrm{SRM}_\phi(G^\pi) = \max_{\pi \in \Pi} \max_{h \in \mathcal{H}} J(\pi, h)$$

where

$$J(\pi, h) = \mathbb{E}[h(G^\pi)] + \int_0^1 \widehat{h}(\phi(u))\,\mathrm{d}u$$

$\mathcal{H}$ is the set of concave functions in the paper, and $\widehat{h}$ is the concave conjugate of $h$. This formulation breaks down a direct $\mathrm{SRM}$ optimization problem into two parts: optimizing the policy $\pi$ while fixing $h$, and updating $h$ while fixing $\pi$.

### augmented state (X,S,C)
To optimize a static objective over the entire return in a Markov decision-making framework, the paper extends the state to $(X_t, S_t, C_t)$:

* $X_t$ is the original environment state,
* $S_t$ is the cumulative discounted reward up to the present,
* $C_t$ is the current discount factor.

It is updated as follows:

$$S_{t+1} = S_t + C_t R_t, \qquad C_{t+1} = \gamma C_t$$

with initial values $X_0 = x_0$, $S_0 = 0$, and $C_0 = 1$. This extension allows the entire return to be decomposed as

$$G^\pi(x_0, 0, 1) = S_t + C_t G^\pi(X_t, S_t, C_t)$$

Therefore, the policy can be represented as a Markov policy in the extended state space, while in the original state space, it can rely on historical information such as cumulative returns.


### inner policy/distribution learning
In inner-layer optimization, given a fixed auxiliary function $h_l$, the goal is to find a policy that maximizes $J(\pi, h_l)$. Since $\int_0^1 \widehat{h}_l(\phi(u))\,\mathrm{d}u$ is independent of action selection when $h_l$ is fixed, the policy's action selection can be written as

$$a_{G,h}(x,s,c) = \arg\max_{a \in \mathcal{A}} \mathbb{E}\!\left[h\bigl(s + cG(x,s,c,a)\bigr)\right]$$

Here, $G(x,s,c,a)$ denotes the return distribution resulting from taking action $a$ in the extended state $(x,s,c)$.


### outer auxiliary update
In outer-layer optimization, fix the policy from the previous round $\pi_{l-1}^*$ and use the return distribution generated from the initial state based on it:

$$\widetilde{G} = G^{\pi_{l-1}^*}(x_0, 0, 1)$$

Update the auxiliary function:

$$h_l = \arg\max_{h \in \mathcal{H}} J(\pi_{l-1}^*, h) = h_{\phi, \widetilde{G}}$$

The paper utilizes the closed-form expression of $\mathrm{SRM}$ to derive $h_{\phi, \widetilde{G}}$ from this return distribution via

$$h_{\phi, Z}(z) = \int_0^1 \left[ F_Z^{-1}(\alpha) + \frac{1}{\alpha}\bigl(z - F_Z^{-1}(\alpha)\bigr)^- \right] \mu(\mathrm{d}\alpha)$$

where $(z - b)^- = 0$ when $z > b$, and $z - b$ otherwise; $\mu$ is the probability measure used in the paper to represent the $\mathrm{SRM}$. The algorithm then fixes the new $h_l$ and re-executes the inner-loop policy and return distribution optimization.


### Verification
If $\pi^{k,l}$ is a greedy policy derived from the $k$-th return distribution estimate and $h_l$, then

$$J(\pi^{k,l}, h_l) \ge \max_{\pi \in \Pi_M} J(\pi, h_l) - \phi(0)c\gamma^{k+1}G_{\max}$$

The paper also proves that $J(\pi_l^*, h_l)$ is bounded, monotonically increasing with outer-loop iterations, and provides a lower bound for the original $\mathrm{SRM}$ objective:

$$J(\pi_l^*, h_l) \le \mathrm{SRM}_\phi(G^{\pi_l^*}) \le \max_{\pi \in \Pi} \mathrm{SRM}_\phi(G^\pi)$$

However, this does not prove that $h_l$ converges to the optimal auxiliary function, nor does it prove that the entire algorithm converges to the globally optimal strategy of the general $\mathrm{SRM}$. Under its formalized assumptions, the paper provides inner error bounds and outer monotonic lower bounds, but does not prove the global optimality of the general $\mathrm{SRM}$.

## Summary
The original financial experiments in the paper include American put option trading and mean-reversion trading; both are conducted in a simulated environment.

### American put option
In American put option trading, the underlying price follows geometric Brownian motion, with an initial price of $P_0 = 1$, strike price $K = 1$, drift $-0.3$, and volatility $0.3$. The agent can choose to exercise the option early or continue holding it. The authors trained $\mathrm{QR\text{-}SRM}$ using different $\mathrm{CVaR}$ levels and reported that as $\alpha$ decreases from $1.0$ to $0.6$ and $0.2$, the strategy becomes more conservative and tends to exercise options earlier, thereby improving the lower-tail metric $\mathrm{CVaR}_{0.2}$ while reducing $\mathrm{CVaR}_{1.0}$ (expected return). This experiment primarily demonstrates that changes in risk preference lead to different exercise strategies.

### Mean-reversion trading
In mean-reversion trading, prices follow an Ornstein–Uhlenbeck process with a long-term mean of $\zeta = 1$ and a mean-reversion rate of $\kappa = 2$. Agents adjust their inventory through trading volume $a_t$; rewards consist of trading profits, transaction costs, and a penalty for the final inventory level. The experimental parameters are set as follows:

* **Horizon & discount**: $T = 10$, $\gamma = 0.99$
* **Inventory & action bounds**: $q_{\max} = 5$, $a_{\max} = 2$
* **Action space**: $21$ discrete actions

The authors tested various risk objectives, including weighted $\mathrm{CVaR}$, the Exponential Risk Measure ($\mathrm{ERM}$), and the Dual Power Risk Measure ($\mathrm{DPRM}$), and compared them with methods such as $\mathrm{QR\text{-}DQN}$, $\mathrm{QR\text{-}CVaR}$, and $\mathrm{QR\text{-}iCVaR}$. The paper reports that $\mathrm{QR\text{-}SRM}$ is capable of learning appropriate policies for different risk objectives; when using $\mathrm{CVaR}$, $\mathrm{QR\text{-}SRM}$ performs similarly to $\mathrm{QR\text{-}CVaR}$; and hybrid risk objectives demonstrate the possibility of balancing different risk metrics.

## Limitation
### 1. Fixed parameters
These trading experiments are simulation tasks with fixed parameters and do not constitute real-market evaluations. The “American put” experiment focuses on exercise decisions; the “mean-reversion” experiment uses a fixed mean-reversion process and a finite time horizon. Although the mean-reversion environment includes transaction costs and terminal inventory penalties, the experiments do not verify whether the methods remain valid under real-market data, market shocks, liquidity constraints, or changes in market mechanisms.

### 2. No stress tests
The original experiments in the paper did not report stress tests, such as price jumps, volatility spikes, or changes in mean-reversion parameters. Therefore, robustness under these conditions cannot be considered part of the paper’s validated findings.

### 3. Methods
The author points out that the current QR-SRM is a value-based method suitable for discrete actions; since the mean-reversion experiment discretizes actions into 21 options, it cannot directly prove that the method is equally effective for continuous trading actions. The algorithm also relies on quantile representations, and the computational cost of action selection scales with the number of actions $A$ and the number of quantiles $N$. The paper specifies the complexity as $\mathcal{O}(AN^2)$.


## Contribution 1: Introducing Static SRM into Distributional RL to Outperform Traditional CVaR
This paper proposes a new algorithm, $\mathrm{QR\text{-}SRM}$, that can optimize a broader range of static spectral risk measures than $\mathrm{CVaR}$.

In the past, static risk optimization in distributional RL has primarily focused on $\mathrm{CVaR}$. However, $\mathrm{CVaR}$ alone can only control the range of downside risk considered through a single parameter, $\alpha$.

The authors extend the optimization objective to:

$$\mathrm{SRM}_{\phi}(Z) = \int_0^1 F_Z^{-1}(u)\phi(u)\,\mathrm{d}u$$

This allows for the expression of a wider range of risk preferences using different risk spectra, including:
* $\mathrm{CVaR}$
* Weighted sum of $\mathrm{CVaR}$s
* Mean-$\mathrm{CVaR}$
* Exponential risk measure
* Dual power risk measure

## Contribution 2: Proposal of the QR-SRM Algorithm and Its Theoretical Analysis
The authors propose $\mathrm{QR\text{-}SRM}$ (Quantile Regression with Spectral Risk Measures).

At its core is an alternating optimization framework:
* **Outer optimization**: Updates the risk-related function $h$ using an exact solution to the return distribution.
* **Inner optimization**: Optimizes the policy using quantile regression.

Additionally, the authors conduct a convergence analysis:
* They proved that, when $h$ is fixed, the inner optimization gradually converges to the corresponding optimal policy.
* They proved that the lower bound of the outer objective is monotonically non-decreasing over iterations.

## Contribution 3:Deriving Intermediate Risk Preferences to Enhance the Theoretical Explanatory Power of the Strategy
The authors utilize the return distribution and the Coherent Risk Measure Decomposition Theorem in Distributional RL 
to derive the corresponding intermediate risk measures for different decision steps.



## Fill-in template
Paper contribution | evidence (section/equation) | explanation | limitation
[To complete by Yin]
