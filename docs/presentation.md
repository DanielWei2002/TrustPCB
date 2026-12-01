# Presentation of future results

Author: DWSH

The shared module `trustpcb.common.presentation` renders supplied estimates without computing metrics, choosing thresholds or fitting models. Historical RQ-specific reporting modules remain pinned by provenance. The defaults in STYLES and PRECISION are the shared configuration. Use a SeriesStyle for a new method and keep its ID, label and encoding consistent across panels.

From an approved workflow or notebook with src on PYTHONPATH, use the following pattern with existing source rows. Run from the checkout root for the illustrated relative output location.

```python
from trustpcb.common.presentation import STYLES, export_report, figure, plot_series

fig, ax = figure("Retained prediction coverage", "Empirical error risk")
for method in dict.fromkeys(row["method"] for row in rows):
    subset = [row for row in rows if row["method"] == method]
    plot_series(ax, [row["coverage"] for row in subset],
                [row["empirical_risk"] for row in subset], STYLES[method],
                kind="risk_coverage")
ax.legend(fontsize=9)
export_report("outputs/supplementary/review-coverage-v1", fig, rows,
              precision={"coverage": 3, "empirical_risk": 4})
```

Pass numeric plotting values in scientific order, using None for undefined risk. Risk–coverage uses right-endpoint steps, including gaps at undefined coverage points. For calibration, plot nonempty bins at their mean predicted confidence against observed correctness and call reliability_axes(ax). For review budgets use the actual budget or achieved referral on the horizontal axis and identify which in the label. For detection metrics, calibration scores, runtimes and ablations use kind="points" for distinct categories. Give runtimes units and identify the hardware, batch size and population in the caption. Use a zero reference for paired differences. Do not connect unrelated categories.

Pass bounds=(lower, upper) and interval_label such as "95% paired bootstrap CI" only for supplied intervals. Use paired None endpoints for unavailable intervals. Standard deviations, confidence intervals and interquartile ranges require distinct labels. Specify matching precision for estimates and interval columns. Keep counts integral and state the denominator for rates.

The default single-panel size is 6.8 by 4.3 inches. Use the size argument for longer labels, ax.annotate for direct annotations and a concise legend when showing multiple series. Inspect the final-size PDF and PNG for overlap. Each fresh output directory contains a vector PDF, 300 dpi PNG, full-precision source.csv and display-formatted table.csv. Include population, split, provenance identifier, units and uncertainty definition in the source rows or accompanying workflow record. Only selected reviewed publication files should be deliberately included from ignored output directories.
