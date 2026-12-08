# TrustPCB

TrustPCB is a research project for reliability-aware PCB defect detection using deep learning and automated optical inspection.

## Project Aim

The project investigates a model-agnostic reliability framework for lightweight PCB defect detection by combining:

- calibrated confidence
- class consistency
- localisation stability
- composite prediction-risk scoring
- selective human-review referral

## Dataset

This project uses the **DsPCBSD+ PCB surface-defect dataset** introduced by Lv et al. (2024).

**Reference**  
Lv, S., Ouyang, B., Deng, Z., et al. (2024). *A dataset for deep learning based detection of printed circuit board surface defect*. Scientific Data, 11, 811.  
DOI: https://doi.org/10.1038/s41597-024-03656-8  
Figshare dataset: https://doi.org/10.6084/m9.figshare.24970329

The DsPCBSD+ dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence.

Raw and processed dataset files are not stored in this GitHub repository. Some generated training visualisations, validation examples and model-output figures in this repository are derived from DsPCBSD+ for research and evaluation purposes and should be interpreted with attribution to the original dataset authors.

## Completed research

RQ1, RQ2 and RQ3 experimental work is complete:

- **RQ1:** matched repeated-training comparison of supplied and similarity-aware splits.
- **RQ2:** detector reliability through confidence calibration, transformation stability and frozen weighted prediction-risk scoring.
- **RQ3:** selective crop review, computational-efficiency benchmarking and held-out referral evaluation.

The completed pre-reorganization state is preserved by the Git tag
`pre-reorganization-rq1-rq2-rq3-complete`.

The subsequent development-only feasibility investigations are complete. Confidence sum and composite sum achieved the same mean error capture. Reducing transformations accelerated serial execution, while the learned scoring candidates fell short of their referral criteria. See the [supplementary phase index](docs/supplementary/README.md) for outcomes, implementation commits and limitations.

## Repository structure

- `src/` contains the reproducible Python implementation.
- `tests/` contains automated verification, including CPU-safe synthetic tests.
- [Editable notebooks](notebooks/) 01–03 use the reconstructed RQ1 modules; 04–09 accompany the supplementary studies. The preservation tag holds the original executed RQ1 notebooks. See the [cell mapping](docs/rq1/notebook_extraction.md).
- `configs/` and `data/splits/` contain scientific configuration and frozen membership manifests. Machine-specific runtime configuration belongs in ignored `configs/local/`.
- `outputs/rq1/`, `outputs/rq2/` and `outputs/rq3/` contain experiment reporting; original early evidence remains in `outputs/tables/`.
- `results/rq1/` contains curated portable RQ1 evidence.
- `runs/` contains execution records and completed RQ2/RQ3 evidence.
- `docs/` contains experiment protocols, documentation grouped by research question and historical migration records.

Completed evidence paths are intentionally preserved because provenance and
downstream code refer to them. See the [pre-conversion artifact inventory](docs/artifact_inventory.md)
for local evidence and known external dependencies. The local checkout does not
contain the raw dataset, model checkpoints or every upstream prediction/calibration
artifact referenced by completed provenance. Missing artifacts must be located
and verified rather than regenerated for housekeeping.

## Research journals and protocols

- [RQ1 matched repeated training](docs/rq1/rq1_workflow.md)
- [RQ1 research journal](docs/rq1/RQ1_Research_Journal.docx)
- [RQ1 historical notebook extraction map](docs/rq1/notebook_extraction.md)
- [RQ2 research journal](docs/rq2/RQ2_Research_Journal.docx)
- [RQ2 data partition](docs/rq2/rq2_data_partition.md)
- [RQ2 detector training](docs/rq2/rq2_detector_training.md)
- [RQ2 confidence distribution](docs/rq2/rq2_confidence_distribution.md)
- [RQ2 calibration analysis](docs/rq2/rq2_calibration_analysis.md)
- [RQ2 calibrator comparison](docs/rq2/rq2_calibrator_comparison.md)
- [RQ2 final Beta calibrator](docs/rq2/rq2_final_calibrator.md)
- [RQ2 transformation stability](docs/rq2/rq2_transformation_stability.md)
- [RQ2 development risk evaluation](docs/rq2/rq2_risk_evaluation.md)
- [RQ2 sensitivity analysis](docs/rq2/rq2_risk_sensitivity.md)
- [RQ2 weighted fusion](docs/rq2/rq2_weighted_fusion.md)
- [RQ2 original final evaluation](docs/rq2/rq2_final_evaluation.md)
- [RQ2 weighted final evaluation](docs/rq2/rq2_weighted_final_evaluation.md)
- [RQ3 research journal](docs/rq3/RQ3_Research_Journal.docx)
- [RQ3 development selective review](docs/rq3/rq3_selective_review.md)
- [RQ3 computational efficiency](docs/rq3/rq3_computational_efficiency.md)
- [RQ3 final evaluation](docs/rq3/rq3_final_evaluation.md)

Name files, folders and experiment identifiers by scientific or computational
purpose. See [research naming](docs/research_naming.md) and the
[historical naming-refactor record](docs/history/naming_refactor.md).
Historical protocol and migration documents retain their original context;
their preparation-time statements are not claims that all artifacts exist locally today.

## Development and reproduction

Follow the [contributor instructions](AGENTS.md) for laptop development and DICC execution. The [reproduction guide](docs/reproduction.md) maps inputs, environment records, workflow order and evidence locations. The next phase is a reassessment guided by the approved Master's research proposal. Design selection remains open.

The three research journals above consolidate the original documentation. The [archive guide](docs/documentation_consolidation.md) explains how to verify historical sources and reporting manifests.
