# Reproducibility

## Experimental design

The repository reproduces the experiments reported for seven hyperspectral datasets:
Pavia University, Salinas, Houston 2018, Indian Pines, Houston 2013, Kennedy Space
Center (KSC), and WHU-Hi-LongKou.

The primary pipeline uses 15x15 spectral-spatial patches, strict spatial
train/validation/test separation, a baseline 2-D CNN, six XAI methods (Saliency,
SmoothGrad, Integrated Gradients, SHAP, Grad-CAM, and LIME), Local WISCA
consensus, and hierarchical class prototypes.

The extended experiments cover five training seeds (42-46), three architectures
(baseline, shallow, residual), development-selected weighting, normalization
sensitivity, failure-focused analysis, class-specificity diagnostics, spectral-aware
prototypes, and leave-one-explainer-out ablation.

## Primary formulation

For each explainer map A, WISCA scaling is

`sign(A) * MinMax(abs(A))`.

The scaled explainer maps are averaged to obtain the sample-level Local WISCA
consensus.  Class Mean is the unweighted average of Local WISCA maps assigned to a
predicted class. WISCA-H uses the top-1 minus top-2 probability margin as the sample
reliability weight for the second aggregation level.

## From scratch

Use an empty `results/` directory and run:

```bash
python run.py full --project-root . --from-scratch
```

This trains all required models, computes XAI maps, runs the controlled mechanism
experiment and extended experiments, and finally generates the cross-dataset analyses.

## Reusing caches

If `results/` already contains trained models and XAI caches:

```bash
python run.py full --project-root . --reuse-only
```

The command fails instead of silently training a missing model.

## Expected outputs

Generated files are stored under:

- `results/<Dataset>/consensus_100/`
- `results/WISCA_Q1_Analysis_WISCA_H_Ablation/`
- `results/WISCA_Q1_Extended_Analysis/`

Selected final tables from the manuscript-producing run are provided under
`reference_results/` for comparison. Small floating-point differences can occur across
hardware/software environments.
