# MH6832 Group 21 final report — review candidate

**Not yet submitted.** Consolidated for discussion and factual confirmation by Yin Ruijun, Jiang Chengrui, Wang Zhenyu and Yu Qing.

- Shared editable version: https://docs.google.com/document/d/1en4CvYIo76ghr_enwNR98XzsDapjELi4vO5-TFwqwvA/edit?tab=t.fqck4g9nw9h6
- Original collaborative draft remains in the first tab.
- Source evidence: main commit `43cd77c7975878205060b295beedaf0100273a2a`; the table and preference calculations use `results/part4_per_seed_summary.csv` exclusively.
- Official course template: A4, 11 pt Latin Modern, 0.95-inch top and bottom margins, 1-inch left and right margins, 1.08 linespread. One core table and one interval figure.
- Compiled PDF: four pages of report body plus one references page. References do not count toward the five-page limit.

## Reproduce and compile
The ZIP contains the pinned CSV, generated plot, and official template along with the final TeX and PDF. In the GitHub review directory, use the existing results file in the repository:
```bash
# From the report review directory in GitHub:
python reproduce_preferences.py --csv ../../results/part4_per_seed_summary.csv
# From the downloaded ZIP directory:
python reproduce_preferences.py
# After generating the plot, compile twice:
pdflatex MH6832_Group21_Final_Report.tex
pdflatex MH6832_Group21_Final_Report.tex
```
Python requires matplotlib. A normal TeX Live or MiKTeX setup with the packages in the course template is sufficient. For Overleaf, upload the .tex and preference_intervals.pdf together and select pdfLaTeX.

## Final team check
- Yin: paper contributions, assumptions, and the interpretation of the original results.
- Jiang: risk-weight derivation, interval endpoints, metric interpretation, and final integration.
- Wang: seed count, training settings, the architecture difference, and checkpoint manifest.
- Yu: stress parameters, matched evaluation protocol, and the small normal-regime baseline discrepancy.
- All members: confirm names, title, limitations, figures, data, and the final PDF before submission.

Raw checkpoint bytes and per-episode paths were not independently replayed in this audit. The mathematical bounds are descriptive across the three observed training seeds, not statistical confidence intervals.
