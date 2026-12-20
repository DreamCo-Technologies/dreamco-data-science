# dreamco-data-science

Data science, reproducible analysis, data validation, and evidence-driven modeling for the DreamCo engineering network.

## Working vertical slice

The package profiles in-memory tabular records without external dependencies. It reports row/column counts, inferred types, missingness, distinct-value counts, numeric ranges, duplicate rows, and a deterministic schema hash. It does not infer causality, train models, or expose row-level private data.

## Development

```bash
python -m pip install --no-deps --no-build-isolation .
python -m unittest discover -s tests -v
```

Use synthetic or owner-authorized data in tests. Dataset rights, split integrity, privacy review, and model evaluation remain separate gates.


## Descriptive statistics and split integrity

The analytics module provides finite numeric validation, mean/median/range, population variance and standard deviation, interpolated quartiles, Pearson correlation, Welch two-sample group comparison, IQR anomaly detection, and train/validation/test ID-overlap checks. It rejects booleans, non-numeric and non-finite observations, oversized input, empty splits, duplicate IDs, and cross-split leakage.

These deterministic checks do not establish causality, dataset rights, privacy approval, or model quality. No model training or external data access is performed.


## Governed Buddy task adapter

The package now exposes a bounded, read-only task adapter at `dreamco_data_science.execute_task`. It supports six allowlisted operations: dataset profiling, numeric summaries, Pearson correlation, train/validation/test split-integrity checks, Welch two-sample group comparison, and IQR anomaly detection.

Task and result schemas are in `contracts/specialist-task.v1.schema.json` and `contracts/specialist-result.v1.schema.json`. Requests require an HMAC signature, key ID, exact target commit, short expiry, nonce, and per-invocation approval. Results are signed and include task/input hashes. Sensitive-looking and explicitly declared columns suppress distinct and numeric summaries.

The host must supply an authenticated approval verifier, a persistent atomic nonce consumer, separate managed HMAC task-verification and result-signing keys of at least 32 bytes each, and the exact expected source commit. The adapter fails closed when any host control is absent. It has no network, filesystem, model-training, or production-write capability.

**Runtime status remains unverified** until Buddy's real authenticated host mounts this adapter and emits a sandbox receipt on the exact approved SHA.

## Authenticated HTTP runtime

The optional `dreamco_data_science.runtime` module exposes `create_adapter_router` and `AdapterRuntime`. It requires the host's authenticated-principal dependency, managed task/result HMAC keys, an exact source commit, and a principal-bound approval verifier. `SQLiteNonceStore` provides atomic durable replay protection for a single-host deployment; a multi-instance deployment must inject a shared database-backed nonce consumer.

Install the runtime extra with `python -m pip install --no-build-isolation '.[runtime]'`. CI installs the `test` extra and exercises the API using test-only keys and principals. The HTTP route is `/internal/v1/data-science/execute`; it is not anonymously exposed and does not train models or write production data. It writes only replay-protection metadata to the configured SQLite nonce store. The host must still deploy and wire the router before runtime status can be promoted.
