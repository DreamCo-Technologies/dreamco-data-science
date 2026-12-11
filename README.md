# dreamco-data-science

Data science, reproducible analysis, data validation, and evidence-driven modeling for the DreamCo engineering network.

## Working vertical slice

The package profiles in-memory tabular records without external dependencies. It reports row/column counts, inferred types, missingness, distinct values, numeric ranges, duplicate rows, and a deterministic schema hash. It does not infer causality, train models, or expose row-level private data.

## Development

```bash
python -m pip install --no-deps --no-build-isolation .
python -m unittest discover -s tests -v
```

Use synthetic or owner-authorized data in tests. Dataset rights, split integrity, privacy review, and model evaluation remain separate gates.


## Descriptive statistics and split integrity

The analytics module provides finite numeric validation, mean/median/range, population variance and standard deviation, interpolated quartiles, Pearson correlation, and train/validation/test ID-overlap checks. It rejects booleans, non-numeric and non-finite observations, oversized input, empty splits, duplicate IDs, and cross-split leakage.

These deterministic checks do not establish causality, dataset rights, privacy approval, or model quality. No model training or external data access is performed.
