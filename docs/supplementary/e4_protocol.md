# E4 threshold-induced missed-defect referral and candidate prioritisation

Author: DWSH

## Fixed exploratory question

On the reused development folds, does weighted reliability improve presentation of
historically correct discarded detections over calibrated confidence? Fix raw
threshold 0.40, 20% crop review and top three candidates per crop. Select crops
once by summed calibrated correctness. The primary estimate is the arithmetic
mean of five within-fold differences in capture, in percentage points. All other
analyses are secondary. No method, threshold or limit will replace this comparison.

Require explicit successful E1, E2 and E3 attempts. Verify the development roster,
component assignments, saved matches, E2 counts and calibration scopes before
analysis. E3 execution and historical integrity must pass regardless of its
scientific decisions. Stop on evidence or accounting failures and retain diagnostics.

## Population and inference

At each raw threshold 0.10, 0.25, 0.40 and 0.50, retain p ≥ threshold and consider
0.01 ≤ p < threshold. Removing the low-confidence suffix preserves original
class-aware one-to-one IoU 0.50 matches. G0 and Gt are unique matched GT IDs
at 0.01 and the operating threshold. Targets are G0 minus Gt, each linked to one
correct discarded prediction. All GT outside G0 remain separate. Incorrect
discarded predictions are negatives for this endpoint, without a background
assumption. Incorrect retained predictions are outside the target.

Use historical four-training-fold Beta correctness C with historical clipping.
Sc is class consistency and Sl localisation stability. Rank higher values first.
S = 0.89 C + 0.01 Sc + 0.10 Sl is a fixed ranking score, not a probability.
The secondary spatial diagnostic ranks C times (1 minus maximum continuous
class-agnostic IoU with any retained box in the crop). Empty retained sets have
maximum overlap zero. Only validation, evaluation and oracles use labels.

## Selection, workload and ceilings

At 5%, 10% and 20% review, select floor(full roster size × budget / 100)
crops, including empty crops in the ranking. Break ties by ascending image ID.
E4A compares uniform random expectation, candidate count, raw and calibrated
maxima and sums, sums of Sc, Sl and S, and the true target-count oracle.
Empty evidence scores zero. All-candidate crop capture is a simulated upper bound.
Uniform selection weights each crop by k/N. Relative workload is presented
candidates divided by the calibrated-sum comparator workload. At the primary
point, maximise targets at exactly k crops under floor(105 × comparator
workload / 100). Adding one to each cost and k to the cap makes E3's exact
dynamic programme accept zero-cost crops without changing feasibility.

E4B fixes the calibrated-sum crops for all rankings. Compare random expectation,
p, C, Sc, Sl, S, the spatial diagnostic and the candidate oracle. Break tied
scores by ascending original source row, including ties from probability clipping.
Present min(n, limit) for limits 1, 3, 5 and all. Credit only distinct targets
linked to presented predictions. With t targets and m presentations in n candidates,
the oracle captures min(t,m), random order expects mt/n and the probability of a hit
is 1 − choose(n−t,m)/choose(n,m). Empty crops contribute zero.

Capture uses every induced target in the fold. Conditional capture divides by
targets in selected crops. Yield divides captures by presented candidates.
Workload reduction is the fraction saved against presenting all selected candidates.
Random ratios use expected counts. Blank CSV and JSON null denote undefined
ratios. Fold means require all five values. Ratios of sums and a single pooled
ranking are supplementary. Report candidate AUROC and non-interpolated average
precision with positive prevalence. AUROC needs both classes and AP needs positives.

## Conditional uncertainty and decision

Use 5,000 paired NumPy default_rng draws with seed 24209199. Within each fold
sample its original number of similarity components with replacement. Keep member
crops together and identify repeated draws by position. Recompute full-roster
budgets and calibrated-sum selection, using image then occurrence to resolve ties.
Each selected occurrence contributes its own unique top-three hits. Multiplicity
weights implement repeated copies of fixed within-crop presentations. Average
fold differences equally. Count replicates with any undefined fold separately
and use linear percentile 2.5% and 97.5% bounds on the valid replicates. Scores
are fixed. Intervals exclude model-refitting uncertainty.

Require ≥ 2 pp mean fixed-crop candidate-oracle headroom over C for eligibility.
Insufficient room limits feasibility and cannot establish absence of information.
Success also requires ≥ 1 pp mean gain, a strictly positive lower interval bound,
identical crops and identical per-crop presentation counts. Undefined criteria
cannot pass. Preserve completed negative results. Stop after these analyses.
This simulation measures presentation opportunities only. It does not measure
human correction, detector recall improvement or industrial deployment.
