# Reproducing TrustPCB

Author: DWSH

## Environment and inputs

Use the preserved DICC environment and its private Conda explicit specification and pip freeze for historical reproduction. The [public constraints](../configs/dicc-constraints.txt) record package versions observed in the RQ1 receipts and RQ3 benchmark provenance. The benchmark used Python 3.11.13 and CUDA 12.4. These constraints are a partial record; the explicit environment includes platform builds and additional dependencies. Keep private package locations local. Preserve the original environment before considering upgrades.

Laptop development uses Python 3.11, unittest and PyYAML 6.0.3 for configuration. Numerical fixtures also use NumPy and SciPy; reporting uses Matplotlib (3.11.2 in the reporting manifest). Use the existing CPU environment and set PYTHONPATH to the checkout's src directory. Run individual synthetic tests relevant to a change. Jupyter is needed only for interactive editing. No GPU or dataset is required for static notebook inspection.

On DICC, use a separate reproduction checkout with its own fresh output directories. Copy [the path template](../configs/paths.example.yaml) to ignored configs/local/paths.yaml. Point dataset_root at the dataset directory containing images/train, images/val, labels/train and labels/val. Keep one verified pretrained yolov8n.pt at the checkout root or under notebooks/. Set PYTHONPATH=src from the checkout root and generate runtime YAML with python -m trustpcb.dataset_config. Use the frozen memberships, settings and seeds documented for each stage.

## Execution order after approval

| Stage | Inputs and protocol | Evidence destination |
|---|---|---|
| Dataset audit and preliminary baseline | The [editable notebooks](../notebooks/) call reconstructed stages for image and annotation checks, similarity review, group allocation and baseline comparisons. Follow the [cell map and DICC commands](rq1/notebook_extraction.md). Record human decisions before split generation. | Fresh reconstruction destinations. Original tables in outputs/tables/ and preliminary logs in runs/preliminary_baseline/. |
| RQ1 matched training | Use the [RQ1 protocol](rq1/rq1_workflow.md) to verify the pretrained identity, plan matched seeds, train on supplied and similarity-aware memberships, and extract paired summaries. | runs/rq1/ and curated results/rq1/ |
| RQ2 detector and calibration | Follow the [partition](rq2/rq2_data_partition.md) and [detector](rq2/rq2_detector_training.md) protocols. Use the selected checkpoint for confidence extraction, correctness labelling, calibrator comparison and final Beta fitting on development data. | data/splits/rq2_train_development_split/ and stage directories under runs/rq2/ |
| RQ2 risk evaluation | Apply the [transformation protocol](rq2/rq2_transformation_stability.md), then development risk evaluation, sensitivity analysis and weighted fusion. Freeze weights and calibrator before the original and weighted held-out evaluations. | runs/rq2/ and reporting copies in outputs/rq2/ |
| RQ3 selective review | Use development risks to [freeze referral thresholds](rq3/rq3_selective_review.md), benchmark both pipelines, then apply the thresholds in the [held-out evaluation](rq3/rq3_final_evaluation.md). | runs/rq3/ and reporting copies in outputs/rq3/ |

The [project index](../README.md) links the protocol and commands for each individual stage. Preserve checkpoint identities and follow each provenance field's hashing convention. Use exact bytes for recorded output digests and LF canonicalization only for fields explicitly defined that way.

## Original notebook editions

The three editable editions follow their tagged counterparts in order. They replace embedded implementations with calls to the mapped Python workflows, remove saved outputs and machine metadata, and use relative configuration. Each records its source Git blob. The preservation tag retains original cells, outputs and metadata. In the audit notebook, complete the generated manual_decisions_required.csv and supply the reviewed copy for the review stage.

## Supplementary feasibility reproduction

Use the commit for each study in the [supplementary phase index](supplementary/README.md) and the privately preserved DICC environment. Verify development inputs and reference-output hashes before execution. Start with A1/A2, then B1. C2 offline and D consume these reference results. C1 supplies the frozen crop roster for C2 runtime, which also requires the C2 shortlist. Preserve the original crop order and distinguish profiling passes from paired timings.

Keep original outputs read-only. For an authorised replay of modules with fixed destinations, use a separate checkout with the verified prerequisite evidence and a fresh target directory. C2 runtime and D allocate fresh private attempt directories. Keep all failed and partial attempts. The next research phase begins with proposal-led reassessment.

For new reports, use the [shared presentation utilities](presentation.md).
