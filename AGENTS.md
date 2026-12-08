# TrustPCB contributor instructions

Author: DWSH

TrustPCB studies split sensitivity, prediction reliability and selective human review for PCB defect detection. Original RQ1–RQ3 work is complete. Preserve the original inputs, results, protocols, provenance, Git history and preservation tag.

## Working layout

Develop and debug on the laptop. Put reusable logic in src/trustpcb/common or the appropriate RQ package, with synthetic tests in tests/. Keep editable notebooks thin and numbered. Import existing workflow functions, use relative paths and clear saved outputs before publication. Keep frozen splits in data/splits/, portable configuration in configs/, reporting in outputs/, curated RQ1 evidence in results/rq1/ and historical execution records in runs/.

## Research decisions

The supplementary A1/A2, B1, C1, C2 and D investigations are complete. Preserve their execution provenance, negative findings and interrupted attempts alongside the original evidence. Consult the [phase index](docs/supplementary/README.md) before proposal-led reassessment. New designs and experiments require separate approval.

Evaluate feasibility on saved evidence first. Obtain DWSH approval for the method, data population, compute and output destination before supplementary work. Keep development selection separate from held-out evaluation. Record the source commit, environment, checkpoint and inputs, seeds, split identities, correctness definition and configuration. Give new runs fresh destinations. Preserve failed or unexpected findings and never fabricate results.

## Public repository

Use DWSH for new first-party material, notebook metadata and generated document properties. Preserve upstream credits. Keep machine paths, SSH settings, tokens and private backup inventories local. Use configs/local/ for private path settings. Review the staged diff, notebook metadata and outputs before publication. Do not stage the raw dataset, environment installation, checkpoints or bulk prediction exports.

## Figures and tables

Use readable type at final print size, high contrast, stable method colours and distinct markers or line styles. Label axes with units and legends with method names. State the population, denominator and uncertainty definition. Use consistent precision within a metric. Prefer vector graphs or at least 300 dpi at final size for new raster exports. Label new analyses separately from historical evidence and retain the source table.

## CRITICAL COMPUTE BOUNDARY

This repository is developed locally on Windows, but computationally intensive research execution belongs on DICC.

### Never run locally
Codex must NEVER run any of the following on the local Windows machine unless the user explicitly overrides this rule for a specific command:

- YOLO model training
- full-dataset inference
- full validation or test evaluation
- multi-seed experiments
- RQ1, RQ2, or RQ3 experimental runs
- GPU/CUDA workloads
- long-running model benchmarking
- large checkpoint evaluation
- dataset-wide preprocessing
- any command expected to be computationally intensive

Do not run commands such as `yolo train`, `model.train(...)`, full-dataset `model.predict(...)`, or equivalent experiment commands locally.

### Local execution is limited to
- syntax checks
- import checks
- unit tests
- configuration/path validation
- synthetic fixtures
- tiny CPU-only smoke tests
- reusable algorithmic logic tests

A local smoke test must use synthetic or deliberately tiny input and must not silently expand to the complete dataset.

### DICC handoff rule
When a task requires real training, GPU computation, full-dataset inference, or scientific experiment execution:

1. prepare the code/configuration locally;
2. verify it using CPU-safe tests;
3. STOP before executing the intensive command;
4. report the exact DICC command or notebook cells that should be run;
5. let the user execute the workload on DICC;
6. analyze the returned DICC results afterwards.

Never substitute a local experiment for a DICC experiment.

### Uncertainty rule
If Codex is uncertain whether a command is computationally intensive, it must NOT run it. Explain the command and ask the user first.
