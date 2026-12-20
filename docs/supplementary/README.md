# Supplementary feasibility studies

Author: DWSH

These studies followed the completed RQ1–RQ3 experiments. Referral screening used the frozen development population of 821 crops and 7,131 retained predictions, five similarity-aware folds and matched 5%, 10% and 20% crop budgets. Mean capture below weights folds and budgets equally. Runtime measurements use the separate frozen C1 subset of 100 development crops.

| Investigation | Notebook in `notebooks/` | Module and verification test stem | Execution and implementation commit |
|---|---|---|---|
| A1/A2 aggregation and workload | 04_baseline_replay_a1_a2.ipynb | a1_a2 | `5e88e3d0beff8ae745f7d063b0b284c5c7ce6ec8` |
| B1 budget-aware fusion | 05_b1_budget_aware_fusion.ipynb | b1 | `a579a9ec2246ccafe84b603e0cd055f5c0017406` |
| C1 transformed-view batching | 06_c1_batched_inference.ipynb | c1 | `99f37db979c9dc289354219cf2e69a075e4e5c1c` |
| C2 offline reduction | 07_c2_fixed_transformation_reduction.ipynb | c2 | `57d1182aa9af42d6d47ad71d836a239efb58b7d7` |
| C2 serial runtime | 08_c2_runtime_validation.ipynb | c2_runtime | `48fe4dd1735c0dd1d5b84a9891b7a610728826d3` |
| D learned crop scoring | 09_d_learned_crop_scoring.ipynb | d | `706b33ead090388e966b511f9c9b10d18043600d` |

For each stem, the module is `src/trustpcb/supplementary/<stem>.py` and the synthetic verification suite is `tests/test_<stem>.py`.

## Findings from the verified result archive

- **A1/A2.** All 4,972 baseline replay checks passed. Confidence sum and historical composite sum both captured 43.15% of errors on average. Direct count ranking captured 42.75%. Reviewed prediction count estimates workload; human inspection time was unmeasured.
- **B1.** Optimised sum tied the inner-selected confidence comparator at 43.15% mean capture. Optimised mean captured 27.53%. Neither reached the one-percentage-point improvement criterion.
- **C1.** The archive records a completed serial configuration averaging 92.35 seconds per 100 crops. Matching took 75.90 seconds in the separate instrumented pass. The private supplementary progress document preserves the detailed findings for batch sizes 4 and 11, both of which failed detection alignment under the approved tolerances. The separate raw batching diagnostic transcript has not been recovered. Neither batch size has a completed benchmark comparison.
- **C2 offline.** All 12 reduced configurations stayed within the one-percentage-point preservation margin against their corresponding full-view aggregation. None exceeded the strongest confidence comparator. One and three views advanced to serial timing.
- **C2 runtime.** Mean times per 100 crops were 0.87, 9.57, 26.55 and 94.24 seconds for zero, one, three and eleven additional views. Against the fresh paired eleven-view reference, one and three views achieved 9.85× and 3.55× speedup. Both still cost more than confidence alone. These measurements apply to the recorded GPU session and crop roster.
- **D.** Learned confidence-only Ridge (D1) captured 43.13% of errors on average. Adding both stability features (D4) yielded 43.14%. Both fell short of the required capture gain against the confidence controls. The target counts errors among retained predictions and excludes undetected defects.

## Private prerequisites and interpretation

For A1/A2, B1, C2 offline and D, preserve the full development roster, grouped fold assignments, prediction and correctness records, calibration provenance, per-view matches, stability scores and historical fusion evidence. A1/A2 also needs the original RQ3 development referral references. B1 consumes A1/A2 results; C2 offline and D verify controls against both. For C1 and C2 runtime, additionally preserve development images, the detector checkpoint, historical fitted Beta calibrator, inference settings and the C1 subset and provenance. Keep C2 runtime repetitions within their original allocation. See the [reproduction guide](../reproduction.md).

These are development feasibility results. Reuse of the development folds limits generalisation claims. The next phase will reassess the findings against the approved Master's research proposal before selecting a design.

## E1 historical evidence verification and export

Author: DWSH

E1 passed DICC verification at `e3b92c0d8c63347efe61f237e1a6cb8161efc869`. [Notebook 10](../../notebooks/10_e1_historical_evidence_verification.ipynb) documents the CPU entry point for [the exporter](../../src/trustpcb/supplementary/e1.py) and its [synthetic verification tests](../../tests/test_e1.py). It checks both frozen fold files, the original development prediction stream, annotation hashes and matching at IoU 0.50 and 0.75. It replays A1/A2 count and maximum calibrated-risk referral and C2 zero-view AUROC using the saved fold-specific Beta fits. The development-wide calibrated confidence column is unsuitable for cross-fitted comparisons.

Each private attempt uses a fresh directory under `outputs/supplementary/e1/`. Only a passing verification produces `e1_results.zip`. Keep the archive, annotations and diagnostic records private. A failed verification requires evidence review before another attempt.

## E2 operating-threshold sensitivity and oracle ceiling

E2 passed DICC verification at `49fd2a329cb54c338f5dd5098c5297e036b342b2`. [Notebook 11](../../notebooks/11_e2_threshold_sensitivity.ipynb) describes the [CPU analysis](../../src/trustpcb/supplementary/e2.py) and its private inputs. [Synthetic verification tests](../../tests/test_e2.py) cover the historical replay gate, threshold filtering, referral arithmetic and export isolation.

E2 requires an explicit verified E1 run. It checks the 0.01 A1/A2 baselines and C2 zero-view AUROC before evaluating 0.10, 0.25, 0.40 and 0.50 with the same fold-specific Beta fits. The primary ceiling compares oracle and confidence-sum capture across 15 equally weighted fold-budget cells. Pooled ranking is supplementary. The oracle constrains reviewed crops alone. Prediction workload is simulated and missed objects are counted separately from retained errors.

Keep each attempt under `outputs/supplementary/e2/` private. Review `verification.json` and `methodology.md` alongside the tables and figures. Only a completed, passing attempt produces `e2_results.zip`.

## E3 retained-error reliability under operating-threshold variation

E3 completed DICC execution at `8db8af4116aee3878df2a097a3ed6f31eeb5ce8e`. Read the [exploratory protocol](e3_protocol.md) and [Notebook 12](../../notebooks/12_e3_retained_error_reliability.ipynb). The [CPU implementation](../../src/trustpcb/supplementary/e3.py) requires explicit private E1, E2 and D attempts. It verifies historical D and E2 references before comparing frozen transfer with threshold-specific refitting. [Synthetic verification tests](../../tests/test_e3.py) include exact workload-constrained ceilings and paired component resampling.

At 0.25 confidence and 20% crop review, compare refitted D4 with refitted D1 and separately with confidence sum. Keep each attempt and its `e3_results.zip` under `outputs/supplementary/e3/` private. Execution success and scientific decisions are separate.

## E4 threshold-induced missed-defect referral and candidate prioritisation

Production DICC execution is pending. The [protocol](e4_protocol.md) and [Notebook 13](../../notebooks/13_e4_missed_defect_reliability.ipynb) describe the [CPU implementation](../../src/trustpcb/supplementary/e4.py) and its [synthetic tests](../../tests/test_e4.py). Supply explicit verified E1, E2 and E3 attempts. E3 scientific decisions do not determine checkpoint eligibility.

E4A compares crop selection across all development crops. E4B compares candidate rankings within the same crops. The primary comparison uses a 0.40 threshold, 20% crop review and three presentations per selected crop at most. Only historically correct discarded predictions count towards capture. Keep the private attempt directory and `e4_results.zip` under `outputs/supplementary/e4/`. The simulation cannot establish human correction.
