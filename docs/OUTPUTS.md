# Output map

Each dataset writes its baseline outputs to `results/<Dataset>/consensus_100/`.
Important files include:

- `experiment_manifest.json` - experiment parameters and method list
- `best_model.keras` - fitted baseline model
- `xai_attributions_100.npz` - cached raw XAI maps
- `evaluation_samples.csv` - held-out evaluation cohort
- `deletion_aopc_by_sample.csv` / `deletion_aopc_summary.csv`
- `stability_by_sample.csv` / `stability_summary.csv`
- `consensus_metrics_summary.csv`
- `wisca_h_ablation_*.csv`
- `mechanism_validation/` - disjoint-cohort controlled mechanism experiment
- `extended_experiments/` - seeds, architectures, weighting, failure analysis,
  spectral prototypes, normalization sensitivity, and class-specificity diagnostics

Cross-dataset outputs are written to:

- `results/WISCA_Q1_Analysis_WISCA_H_Ablation/`
- `results/WISCA_Q1_Extended_Analysis/`
