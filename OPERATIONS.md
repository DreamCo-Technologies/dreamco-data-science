# Operations

Dataset validation and reproducible descriptive analytics.

Buddy must discover this repository through dreamco-repo.json and a reviewed adapter. CI is validation-only and requires no credentials. No production deployment, hardware actuation, GPU workload, model training, or external write is enabled by default.

Local tests: PYTHONPATH=src python -m unittest discover -s tests -v

Release only after all CI checks pass, API contracts are reviewed, and the central registry pins the approved commit SHA.
