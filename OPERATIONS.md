# Operations

## Purpose
Dependency-free dataset profiling, numeric validation, descriptive statistics, correlation analysis, and train/validation/test split integrity checks.

## Local validation
Requires Python 3.11 or newer:

```bash
python -m pip install --no-deps --no-build-isolation .
python -m compileall -q src
python -m unittest discover -s tests -v
```

## Runtime and data boundaries
- This repository is a specialist library, not the central Buddy orchestrator.
- Buddy discovery reads `.dreamco/capability.json`; discovery must not execute repository code.
- Operations process caller-supplied rows in memory; no external data store or remote source is connected by default.
- Do not ingest private/customer data or export row-level data without explicit authorization and a separate privacy review.
- Dataset profiling and split-integrity checks are not model training, model evaluation, or proof of data rights.
- No remote training, paid compute, network writes, or production data mutations are enabled.
- CI is validation-only.

## Release checklist
1. Exact-head Python CI and Buddy intake checks pass.
2. Domain owner reviews numerical correctness and data privacy boundaries.
3. Source rights, dataset provenance, split integrity, and retention are reviewed for each real dataset.
4. The central Dreamcobots registry pins the approved immutable commit SHA.

## Buddy capability manifest
`.dreamco/capability.json` describes implemented but runtime-unverified offline data operations. It does not claim external data connectivity, training, or production readiness.


## Buddy task adapter

The package exports a local read-only adapter through `dreamco_data_science.execute_task`. It accepts only the six operations listed in README.md and enforces a strict task shape, HMAC signature, key ID, exact target commit, short expiry, per-invocation host approval, and replay prevention.

The host must inject:
- a trusted approval verifier tied to the authenticated principal and policy decision;
- an atomic persistent nonce consumer (an in-memory set is not sufficient in production);
- separate secret-manager-backed task-verification and result-signing HMAC keys (at least 32 bytes each) and key identifiers;
- the exact source commit SHA that is actually running.

Discovery remains read-only and does not execute repository code. The adapter returns aggregate results and signed provenance hashes, never source rows. Missing host dependencies fail closed. The adapter's existence does not establish central Buddy runtime integration or production readiness.


### Statistical interpretation limits

- Welch comparison assumes independent observations and returns a two-sided p-value. It does not verify random assignment, does not apply a multiple-comparison correction, and does not authorize a causal conclusion.
- IQR anomaly detection returns fences and a capped set of row positions; it never returns outlier cell values.
- Neither operation replaces experiment design/power analysis, seasonality-aware anomaly models, independent holdout evaluation, or owner-approved interpretation.
