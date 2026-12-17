# E3 retained-error reliability under operating-threshold variation

Author: DWSH

## Scope and primary question

This protocol is fixed before E3 execution on previously examined development data.
All findings are exploratory. E3 provides neither independent confirmation nor prospective preregistration.
Use only the verified E1 and E2 attempts and the original D attempt, supplied explicitly.
The frozen detector, historical grouped folds and matched prediction identities remain unchanged.

The primary estimate is the arithmetic mean over five folds of refitted D4 capture
minus refitted D1 capture at raw confidence ≥ 0.25 and 20% crop review.
Repeat the decision separately against confidence sum for operational competitiveness.
Other thresholds (0.01, 0.10, 0.40, 0.50), budgets (5%, 10%), frozen transfer,
D0–D3 ablations and all other contrasts are descriptive. Never substitute a winner.
Report the 15-cell mean separately from each budget mean, the ratio of summed
fold counts and the supplementary single pooled ranking of out-of-fold scores.

## Verification and modelling

Require E1 and E2 PASS, input and source identities and the historical D attempt
under `outputs/supplementary/d/<uuid>/`. Replay original D at 0.01 including
nested fits, penalties, scores, clipping, referrals, pairs and decisions. Check E2
controls at every threshold before new learned scoring. Require exact identifiers,
integers, penalties and selection order. Allow at most 1e-12 absolute difference
for continuous quantities to accommodate floating-point serialization and arithmetic.
Stop on missing evidence, disagreement or undefined D inner selection. Preserve failed attempts.

Filter the fixed post-NMS stream inclusively before aggregation. Lower scores cannot
alter retained matches under the historical greedy source-row tie rule. The target
is the count of incorrect retained predictions at class-aware IoU 0.50. Exclude misses.
Use historical Beta correctness C with the original clipping and full 0.01 fit populations.
D0 uses count n. D1 adds sum and maximum of q = 1 − C. D2 adds summed class
inconsistency to D1, D3 adds summed localisation instability to D1 and D4 adds both.
Other controls are count, sum of q, sum of frozen 89/1/10 V1 risk and analytical
uniform selection among eligible crops. Random expected capture is k/N eligible
when errors exist. Expected prediction workload is k times eligible mean count.
Random yield and residual rate are ratios of expected counts.

Transfer uses the saved outer model only on its own held fold. Refitting uses D's
nested routine, with an E3 adapter that loads the verified D Beta models by training
fold tuple and forbids new calibration. Each outer training set rotates four inner
validations. Training features exclude their own fold from calibration, and validation
features use only their corresponding training folds. Fit centres and population
standard deviations on nonempty training crops only, using scale one for constants.
Minimise mean squared loss plus lambda times squared coefficient norm with free
intercept. Choose among 0.001, 0.01, 0.1 and 1 by mean inner capture across folds
and budgets, preferring larger lambda on ties. Refit on the four outer training folds.
Clip scores to [0,n]. Empty crops receive zero and remain in budget denominators.

## Referral, ceilings and uncertainty

Rank eligible crops by descending score then ascending image ID. Select exactly
k = min(eligible, floor(full roster size × budget / 100)). Capture divides referred
errors by all retained errors. Yield divides by reviewed predictions. Residual rate
divides remaining errors by unreviewed predictions. Workload fraction uses retained
predictions and coverage uses all crops. Workload simulates inspection, without
assuming correction. Blank CSV fields and JSON null indicate undefined results.
Equal-weight means require all constituent captures.

Rank by actual error count for the crop-only ceiling. At the primary point solve
exact cardinality-constrained 0/1 dynamic programmes in each fold separately for
each comparator, with prediction cap floor(105 × comparator workload / 100).
Report the mean of fold-specific constrained gains and loss from the crop-only ceiling.
These are descriptive upper bounds. Do not recompute constrained optima in bootstrap samples.

Use 5,000 paired replicates with NumPy default_rng seed 24209199. Within each
fold draw its original number of similarity components with replacement. Carry all
member crops together, ordering duplicate image IDs by draw position. Recompute
eligibility, full-roster budgets, rankings and capture on identical draws. Average
fold differences equally. Count replicates with any undefined fold and omit them
from linear percentile 2.5% and 97.5% limits. Fixed out-of-fold scores condition
the intervals on fitted models and exclude refitting uncertainty.

## Decisions and stopping

For each comparator require mean constrained headroom ≥ 2 percentage points,
mean gain ≥ 1 percentage point, paired lower limit > 0, identical crop counts and
D4 workload ≤ 1.05 times comparator workload in every primary fold. Report
insufficient headroom separately from evidence about stability. Undefined criteria
cannot pass. Preserve completed negative and infeasible results. Stop after these
comparisons without expanding features, tuning or promoting secondary methods.
