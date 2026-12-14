# Contributing

For reproducibility-related changes, please keep the numerical protocol unchanged
unless the change is explicitly documented as a new experiment. Before submitting a
change:

```bash
python -m compileall -q experiments analysis wiscah
pytest -q
```

Do not commit raw datasets, trained models, XAI caches, or generated `results/`.
