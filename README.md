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
