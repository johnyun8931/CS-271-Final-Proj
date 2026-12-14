# Confidence-weighted PostgreSQL index decisions

This machine learning project compares hard and soft targets, with and without confidence weighting, for single-column index decisions. The frozen synthetic PostgreSQL benchmark contains 864 decisions. All model experiments, the common-corruption robustness evaluation, and the failure cases reproduce from the included snapshots without a live PostgreSQL server or a GPU.

| Phase | Deliverables |
| --- | --- |
| 1 | [Proposal](phase-1/phase-1-proposal.pdf), [dataset card](phase-1/README.md), [PostgreSQL dataset generator](phase-1/dataset-generation/README.md) |
| 2 | [Baseline and technical specification](phase-2/phase-2-baseline-and-specification.pdf), [metrics](phase-2/results/baseline_metrics.json) |
| 3 | [Methodology and diagram](phase-3/phase-3-methodology.pdf), [offline experiment dashboard](phase-3/results/experiment_dashboard.html) |
| 4 | [IEEE LaTeX paper draft](phase-4/paper/final-paper.tex), [robustness, failure cases, and latency](phase-4/results/final_evaluation.json) |

## Reproduce the experiments

From this repository root, use Python 3.13.3 in a virtual environment. The original run used a single CPU thread on Windows 11.

```text
python -m pip install -r phase-2/requirements.txt
python -B phase-1/profile_dataset.py
python -B phase-2/run_baseline.py
python -B phase-3/run_experiments.py
python -B phase-4/run_final_evaluation.py
```

Every experiment uses the same SHA-256-verified CSV. The scripts write JSON metrics and, where applicable, per-decision predictions to their phase's results directory. Randomized feature corruption uses 20 fixed draws per setting. Model metrics and qualitative cases are reproducible with the pinned environment. Wall-clock fit times and CPU latency percentiles vary with hardware and load.

To recreate the dataset with fresh measurements, follow the [PostgreSQL replay and labeling instructions](phase-1/dataset-generation/README.md). Live replay writes separate exports so the frozen files used in the reported experiments stay intact.

## Build the paper

The paper uses the standard `IEEEtran` conference class. Its tables and figure are checked in, so compiling the existing paper only needs a TeX installation with `IEEEtran`, `amsmath`, `booktabs`, `graphicx`, and `url`.

```text
cd phase-4/paper
pdflatex -interaction=nonstopmode -halt-on-error final-paper.tex
pdflatex -interaction=nonstopmode -halt-on-error final-paper.tex
```

To regenerate the table rows and vector figure from the saved JSON, install Matplotlib 3.11.2 and run `python -B phase-4/make_paper_assets.py` from the repository root. The text quotes results from the checked-in benchmark run. Update the quoted timing values if replacing the published timing table with measurements from another machine.

The Phase 4 experiment tests common telemetry corruptions on the legacy shifted workload. A new PostgreSQL replay with unseen SQL templates would answer a separate question about how the models generalize when the underlying workload and its measured reference actions change.
