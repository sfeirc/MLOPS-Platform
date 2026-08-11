# Technical report

## Scope and evidence

Sentinel implements a local, single-node reference of the data-to-monitoring-to-controlled-retraining
lifecycle. The 2026-08-11 verification used Python 3.12.13 on Windows 11, the package versions in
benchmark metadata, synthetic data, and commit `c03a422` for the recorded benchmark.

## Verified behavior

- 14 automated tests passed locally: contract failures, deterministic features, model learning,
  region exclusion, PSI/KS, delayed-label drift, API endpoints, lifecycle, and corrupt artifacts.
- Staging simulation trained, gated, deployed, became ready, and served a prediction.
- The demo kept normal traffic healthy, detected a deterministic shift as critical, retrained, rejected
  the challenger on independent constraints, and retained production v1.
- Six failure scenarios produced [`../reports/failure-scenarios.json`](../reports/failure-scenarios.json).
- The loopback benchmark completed 720 measured requests with zero HTTP errors. At concurrency 16,
  throughput was 110.97 requests/s and p95 latency was 463.68 ms; this exposes saturation rather than
  supporting a broad capacity claim.

## Controls implemented

Content-addressed datasets, strict validation, shared feature code, recorded environment/run lineage,
constrained model states, checksummed artifacts, atomic manifests, explicit production approval,
multi-dimensional gates, request telemetry, transparent drift statistics, delayed labels, and safe
candidate rejection.

## Unverified or unavailable

Docker was not installed locally, so the Docker build was not executed on this host. GitHub Actions
have been authored but have not run because the local repository has no remote. No load test across
machines, recovery drill with real backups, penetration test, HA test, or real-data model validation
has been performed. These gaps prevent a production-readiness claim.

