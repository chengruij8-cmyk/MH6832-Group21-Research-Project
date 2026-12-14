# Yin Ruijun — Part 1 starter
Read paper sections 1–5, 6.2, Table 2, Appendix J.2/K. Source https://proceedings.mlr.press/v267/moghimi25a.html.
1. Explain risk-neutral expected reward vs lower-tail CVaR vs SRM (normalized nonincreasing quantile weights).
2. Explain static risk objective, augmented state (X,S,C), inner policy/distribution learning and outer auxiliary update. Verify theorem assumptions; do not claim global optimality for general SRM.
3. Summarize original trading experiment and limitations; distinguish paper findings from our stress extension.
Deliver: update research/paper_review.md with page/equation references; create presentation/part1_yin.md and report/part1_yin.md. Slides 1 title/motivation, 2 risk spectra, 3 algorithm contribution/limitations. 3 minutes. Issue #1 due Dec 14. Hand off verified claims to Jiang.






## Q1:Explain risk-neutral expected reward vs lower-tail CVaR vs SRM (normalized nonincreasing quantile weights).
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






## Fill-in template
Paper contribution | evidence (section/equation) | explanation | limitation
[To complete by Yin]
