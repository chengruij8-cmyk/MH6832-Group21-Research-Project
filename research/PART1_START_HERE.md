# Yin Ruijun — Part 1 starter
Read paper sections 1–5, 6.2, Table 2, Appendix J.2/K. Source https://proceedings.mlr.press/v267/moghimi25a.html.
1. Explain risk-neutral expected reward vs lower-tail CVaR vs SRM (normalized nonincreasing quantile weights).
2. Explain static risk objective, augmented state (X,S,C), inner policy/distribution learning and outer auxiliary update. Verify theorem assumptions; do not claim global optimality for general SRM.
3. Summarize original trading experiment and limitations; distinguish paper findings from our stress extension.
Deliver: update research/paper_review.md with page/equation references; create presentation/part1_yin.md and report/part1_yin.md. Slides 1 title/motivation, 2 risk spectra, 3 algorithm contribution/limitations. 3 minutes. Issue #1 due Dec 14. Hand off verified claims to Jiang.






## Q1:Explain risk-neutral expected reward vs lower-tail CVaR vs SRM (normalized nonincreasing quantile weights).
### Risk-neutral expected reward
The risk-neutral objective is to maximize the expected value of the discounted return G over the entire period:


E[G]=01FG-1(u)du

From a quantile perspective, it assigns the same weight to all quantile positions u[0,1], corresponding to the risk spectrum in SRM:


(u)=1

This does not mean that every return outcome is equally likely, but rather that the evaluation does not place additional emphasis on low-return quantiles: both good and bad outcomes influence decision-making through their contribution to the average return. Therefore, even if a strategy occasionally produces very poor returns, it may still outperform a more stable strategy as long as its average return is sufficiently high. Under the notation used in the paper, the risk-neutral objective is also equivalent to CVaR1(G)=E[G].


### Lower-tail CVaR
Under the return-maximization framework of this paper, CVaR refers to the average of the outcomes corresponding to the lowest  proportion of the return distribution:


CVaR(G)=10FG-1(u)du,(u)=11[0,](u)

For example, CVaR0.2 is the average of the lowest $20\%$ of returns, not the 20th percentile return itself. Unlike expected return, CVaR focuses its evaluation on the lower tail: the smaller  is, the more the objective emphasizes the worst portion of the outcomes; when =1, it degenerates into expected return. Because returns above the lower tail range (for <1) do not directly contribute to this CVaR value, optimizing solely for lower-tail CVaR can sometimes overlook the better outcomes in the distribution.

### Spectral Risk Measure (SRM)
SRM generalizes the two objectives mentioned above to a weighted evaluation of the entire return distribution:


SRM(G)=01FG-1(u)(u)du

where the risk spectrum :[0,1]R+ is a non-increasing function and satisfies the normalization condition


01(u)du=1

The risk spectrum determines the relative weights of different percentiles in the objective; in accordance with the return-maximization convention used in this paper, a non-increasing  assigns higher relative weights to percentiles with lower returns. CVaR is a special case of SRM, and a weighted combination of a finite number of CVaRs is also an SRM:


SRM(G)=iwiCVaRi(G),wi0,iwi=1

Therefore, SRM can emphasize only poor returns, or it can assign weights to a broader range of return distributions (such as CVaR1, which corresponds to expected return) while prioritizing the lower tail. It should be noted that the specific risk preference of SRM depends on the chosen  or weights wi: SRM itself does not guarantee that high returns will be taken into account.

### Comparison
| Objective | Corresponding Percentile Weight | Key Considerations | Possible Trade-offs in Strategy |
| :--- | :--- | :--- | :--- |
| E[G] | (u)=1, All percentile positions have the same weight | Average return | Willingness to accept poorer results in exchange for a higher average return |
| CVaR(G) | Weigh only the lowest α percentiles | Low-tail, poor results | Places greater emphasis on worst-case scenarios, but may overlook returns outside the low tail |
| SRM(G) | Determined by a non-increasing and normalized ϕ | Overall risk appetite defined by the spectral function | Allows for flexible adjustment between the weighting of the lower tail and the contributions of other quantiles |
Expected return, lower-tail CVaR, and SRM are not simply different descriptions of the same strategy; rather, they are distinct optimization objectives that may lead to the selection of different strategies.




## Fill-in template
Paper contribution | evidence (section/equation) | explanation | limitation
[To complete by Yin]
