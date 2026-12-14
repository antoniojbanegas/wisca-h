# WISCA-H

**WISCA-H** is a hierarchical extension of WISCA (Weighted Scaled Consensus
Attributions) for constructing class-level explanation prototypes from multiple local
XAI methods in hyperspectral neural networks.

The method has two levels:

1. **Local WISCA consensus:** normalize and combine six attribution methods for each sample.
2. **Hierarchical aggregation:** combine sample-level Local WISCA maps within each predicted class, either uniformly (Class Mean) or with a reliability weight (WISCA-H).

The repository contains the complete experimental code used for the seven-dataset
study, including the controlled mechanism experiment, robustness across seeds and
architectures, normalization sensitivity, failure analysis, class-specificity diagnostics,
spectral-aware prototypes, and explainer ablation.

## Repository structure

```text
WISCA-H/
├── experiments/        # Seven dataset pipelines + extended experiments
├── analysis/           # Cross-dataset statistical analyses
├── wiscah/             # Lightweight reusable core equations
├── scripts/            # Convenience launchers
├── tests/              # Unit tests for the core formulation
├── docs/               # Reproducibility, datasets, and output documentation
├── reference_results/  # Small final tables for reproducibility checks
├── data/                # Downloaded data (not tracked)
├── results/             # Generated models/caches/results (not tracked)
├── run.py               # Main command-line entry point
├── requirements.txt
└── CITATION.cff
```

## Installation

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For GPU acceleration, install the TensorFlow/CUDA combination appropriate for your
system before starting the full experiments.

## Run the complete study from scratch

From the repository root:

```bash
python run.py full --project-root . --from-scratch
```

This command trains the baseline and robustness models, computes the six XAI methods,
builds Local WISCA and WISCA-H explanations, runs the controlled and extended
experiments, and performs the cross-dataset statistical analyses.

A complete run is computationally expensive, particularly SHAP, LIME, the five-seed
robustness study, and the three-architecture study.

## Resume or reuse previous computations

Normal execution reuses existing models and XAI caches when available:

```bash
python run.py full --project-root .
```

To require all reusable artifacts to exist and forbid fallback training:

```bash
python run.py full --project-root . --reuse-only
```

Run only one dataset, for example:

```bash
python run.py pavia --project-root . --from-scratch
```

Run only the cross-dataset analyses:

```bash
python run.py analysis --project-root .
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the full protocol.

## Core formulation

For an attribution map `A`, the WISCA normalization used by the primary method is:

```text
sign(A) * MinMax(abs(A))
```

For sample `i`, the normalized maps from Saliency, SmoothGrad, Integrated Gradients,
SHAP, Grad-CAM, and LIME are averaged to obtain the **Local WISCA consensus**.
WISCA-H then aggregates Local WISCA maps for samples assigned to class `c`, using the
sample's top-1 minus top-2 predicted-probability margin as reliability weight.

The unweighted **Class Mean** is retained as the direct hierarchical baseline.

## Reference results

Selected manuscript tables are included under `reference_results/`. They are intended
for checking a reproduction without committing large model and XAI cache files.

## Original WISCA

WISCA was introduced in:

Banegas-Luna AJ, Perez-Sanchez H, Martinez-Cortes C. *WISCA: A Consensus-Based
Approach to Harmonizing Interpretability in Tabular Datasets*. Machine Learning and
Knowledge Extraction. 2026;8(4):97. https://doi.org/10.3390/make8040097

## Citation

Citation metadata are provided in `CITATION.cff`. The WISCA-H article citation/DOI
should be added after publication.

## Data and generated artifacts

Raw datasets, fitted models, cached attribution arrays, and generated `results/` are not
committed to Git because of their size. The scripts download the datasets when needed
and regenerate all derived artifacts.

## Licence

No software licence is included yet. Choose and add the licence you intend to use
before making the repository public (for example MIT, BSD-3-Clause, GPL-3.0, or a
more restrictive research licence).
