# Sentinel MLOps

[![CI](https://github.com/sfeirc/MLOPS-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/sfeirc/MLOPS-Platform/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A governed credit-risk model lifecycle that turns validated data into a monitored FastAPI deployment, detects drift with transparent statistics, and rejects unsafe challengers without changing production.**

> Status: executable reference platform tested on synthetic data. It is not claimed to be a
> deployed, production-ready banking system. The evidence below comes from committed raw runs.

![Sentinel control plane after drift-triggered challenger rejection](docs/assets/dashboard.png)

*Dashboard captured from the deterministic demo: 1,100 requests, critical drift, challenger v2
rejected by policy, and champion v1 still serving with zero recorded request errors. See the
committed [timeline](reports/latest-demo.json) and [gate report](reports/latest-demo-evaluation.json).*

## What is technically impressive here?

| Engineering problem | Implemented control | Reproducible evidence |
|---|---|---|
| Training-serving skew | One serialized, versioned feature pipeline is used by batch training and record inference | [equivalence tests](tests/test_features_model.py) |
| Unsafe metric-only promotion | Seven gates plus a separate, attributed production approval step | [challenger report](reports/latest-demo-evaluation.json) |
| Corrupt or partial deployment | SHA-256 artifact preflight and atomic environment-manifest replacement | [failure evidence](reports/failure-scenarios.json) |
| Silent population change | Directly implemented fixed-bin PSI and empirical two-sample KS, plus delayed-label PR-AUC | [monitoring implementation](src/risk_platform/monitoring.py) |
| Irreproducible performance claims | Raw per-request measurements, hardware/OS/packages, Git SHA, config, and generated figure | [benchmark run](benchmarks/results/20260811T080301Z) |
| Uncontrolled retraining | Drift can create a candidate, but only champion/challenger evidence can move it to staging | [controller](src/risk_platform/orchestrator.py) |

[Architecture](docs/architecture.md) · [ADRs](docs/adr/README.md) ·
[Model card](docs/model-card.md) · [Data card](docs/data-card.md) ·
[Runbook](docs/runbook.md) · [Known limitations](docs/limitations.md)

## Why this matters across industries

The domain here is credit risk, but every control in the table above is a general governed-ML-lifecycle problem: training-serving skew, unsafe promotion, corrupt deployment, silent population drift, and uncontrolled retraining show up identically whether the model scores loan defaults, flags industrial-sensor anomalies, or drives a consulting client's forecasting pipeline. That makes this directly relevant to finance/banking (the literal domain), to tech/AI (MLOps governance is the same problem regardless of what the model predicts), and to any regulated or safety-conscious deployment — oil & gas/industrial monitoring, healthcare, consulting engagements — where a model quietly drifting out of validity has to be caught before it causes a bad decision, not after.

## Killer demo

```bash
python -m pip install -e .
make demo
```

The command trains and explicitly approves a bootstrap champion, starts the API, sends normal traffic,
introduces a deterministic population shift, raises a drift event, trains a challenger, runs
seven gates, rejects the challenger, proves the API still serves the champion, and writes an
HTML dashboard. No credentials or manual configuration are required. Windows without `make`
can run `python scripts/run_demo.py`.

The recorded [`demo timeline`](reports/latest-demo.json) and
[`gate report`](reports/latest-demo-evaluation.json) produced this path:

```text
production v1 healthy → 250 normal requests → critical drift → candidate v2 → rejected → production remains v1
```

## Architecture

```mermaid
flowchart LR
    A[Versioned raw CSV] --> B[Data contract]
    B --> C[Deterministic features]
    C --> D[NumPy logistic training]
    D --> E[(Experiment tracker)]
    D --> F[(Model registry)]
    F --> G[Champion/challenger report]
    G -->|pass| H[Staging]
    H -->|explicit approval| I[Atomic production manifest]
    G -->|fail| J[Archived / rejected]
    I --> K[FastAPI inference]
    K --> L[(Request telemetry)]
    L --> M[PSI + empirical KS + delayed labels]
    M -->|threshold crossed| N[Controlled retraining]
    N --> G
```

SQLite is the local control-plane store; model and feature artifacts are checksum-verified files.
The service exposes `/predict`, `/health`, `/ready`, `/model-info`, `/metrics`, `/labels`, and
`/dashboard`. See the [architecture and lineage diagrams](docs/architecture.md).

## Measured results

One Windows loopback run at commit `c03a422` used one Uvicorn process, monitoring writes enabled,
240 measured requests per level, and 20 warmups. These numbers do not estimate production capacity.

| Concurrent clients | Throughput (requests/s) | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|
| 1 | 75.65 | 13.13 | 15.75 | 17.01 | 0 |
| 4 | 105.16 | 26.06 | 90.73 | 158.34 | 0 |
| 16 | 110.97 | 63.04 | 463.68 | 1,278.09 | 0 |

Throughput flattened beyond four clients while tail latency grew sharply; the single-process API
and synchronous SQLite telemetry path were saturated on this host. Raw measurements, exact
software/hardware metadata, and the generated plot are in
[`benchmarks/results/20260811T080301Z`](benchmarks/results/20260811T080301Z).

![Measured loopback latency and throughput](benchmarks/results/20260811T080301Z/latency-throughput.png)

The demo challenger improved PR-AUC on 211 shifted holdout rows (`0.3774 → 0.3814`) but was still
rejected: the evaluation set was below the 500-row policy and its regional TPR gap was `0.3889`,
above the configured `0.20`. This is the intended proof that a higher ranking metric cannot replace
the production model by itself.

## Why this is difficult

- Training and serving call the same serialized feature implementation, preventing duplicated logic.
- State transitions are constrained, audited, and separated from deployment approval.
- Checksums and atomic manifests keep a broken candidate from mutating the active deployment.
- Drift uses fixed reference bins and empirical distributions rather than hiding behind one library call.
- Delayed labels are joined through request IDs before performance drift can be assessed.
- Reproducibility spans data, code, features, parameters, environment, artifacts, reports, and measurements.

## Quick start

Requires Python 3.11+; CI and the reference container use Python 3.12.

```bash
python -m pip install -e ".[dev]"
make test
make demo
```

For the containerized production configuration:

```bash
docker compose up --build
# API: http://localhost:8000  Dashboard: http://localhost:8000/dashboard
```

Staging uses a separate deployment manifest and policy:

```bash
docker compose -f docker-compose.yml -f docker-compose.staging.yml up --build
# http://localhost:8001
```

Docker assets are CI-built; Docker was unavailable on the machine that generated the committed
benchmark, so no local Docker-build result is claimed.

## Implementation details

| Concern | Implementation | Evidence |
|---|---|---|
| Data | Content-addressed CSV + manifest; schema, null, range, category, duplicate, outlier, target and imbalance checks | `tests/test_data.py` |
| Features | Versioned numeric/derived/one-hot pipeline; saved means/scales and lineage; region monitoring-only | `tests/test_features_model.py` |
| Training | Inspectable, L2-regularized NumPy logistic regression with recorded loss and threshold selection | model artifact + experiment DB |
| Tracking | SQLite run log with Git SHA, data/features, parameters, metrics, duration, environment and artifact | dashboard / tracker tests |
| Registry | candidate → staging → production → archived; reason, actor, timestamp, rollback | model events table |
| Gates | PR-AUC delta, FPR, p95 scoring latency, size, regional TPR gap, validation rows, data quality | JSON evaluation report |
| Deployment | Checksum preflight and atomic environment manifest; production requires an explicit actor | broken-artifact test |
| Monitoring | request/error/latency/model/prediction/confidence/features plus PSI, KS and delayed-label PR-AUC | drift tests and dashboard |

Library use is explicit: FastAPI/Uvicorn provide HTTP serving, Pydantic validates requests,
Prometheus Client exports metrics, pandas/NumPy provide tabular and numerical primitives, and
Matplotlib generates benchmark figures. Data validation, feature transformation, training,
tracking, registry transitions, gate policy, artifact integrity, drift statistics, and the retraining
controller are implemented in this repository.

## Tests and CI

`make test` runs unit, data-contract, model, drift, lifecycle, artifact-integrity, and API tests.
`make staging` trains, gates, deploys, and probes an isolated staging service. `make failures`
records all intentional failures in [`reports/failure-scenarios.json`](reports/failure-scenarios.json).

```mermaid
flowchart LR
    PR[Push / pull request] --> Q[Format + Ruff + mypy]
    PR --> T[Unit + data + model tests]
    PR --> S[pip-audit + Bandit]
    PR --> P[Wheel / sdist build]
    PR --> C[Docker Buildx]
    Q --> ST[Staging lifecycle simulation]
    T --> ST
    P --> ST
```

GitHub Actions run the same quality, package, container, security, and staging checks on `main`.
The current remote result is authoritative on the
[Actions page](https://github.com/sfeirc/MLOPS-Platform/actions); local verification details are in
the technical report.

## Benchmarks

Run `make benchmark`. The protocol always stores raw CSV, summary JSON, environment/hardware
metadata, Git commit, configuration, and a generated PNG. See the
[benchmark protocol](benchmarks/README.md) before comparing runs from different hosts.

## Engineering decisions

The [ADR index](docs/adr/README.md) records alternatives, trade-offs, disadvantages, and consequences.
Key choices include an inspectable local tracker rather than MLflow, explicit approval after gates,
fixed-bin PSI plus empirical KS, and atomic file manifests for deployment.

## Failure modes prevented

| Failure | Safe reaction |
|---|---|
| Malformed or modified data | Contract/checksum failure before training |
| Feature skew | One serialized pipeline used by batch and record inference |
| Metric-only promotion | Independent constraints plus explicit approval |
| Broken artifact | Preflight rejection; active manifest stays unchanged |
| Failed deployment | Atomic replacement; previous manifest remains readable |
| Drift without enough evidence | Alert/retrain may occur, but minimum evaluation rows block promotion |
| Worse challenger | Registry archives it with failed gates and reason |
| Missing model at startup | Liveness remains available; readiness returns 503 |

## Known limitations

- Synthetic data cannot validate business value, fairness, calibration, or regulatory suitability.
- SQLite and local artifacts are deliberate single-node choices, not a highly available control plane.
- Authentication, authorization, secrets management, TLS, PII controls, audit export, and tenancy are absent.
- Drift thresholds are policy examples and need statistical power analysis plus domain review.
- The regional TPR gap is only a screen; it is not a legal or causal fairness assessment.
- Delayed labels are accepted through an API, but identity resolution and label-quality controls are simplified.
- The benchmark is one loopback host run; containers were not locally benchmarked.

See [all limitations and production deltas](docs/limitations.md).

## Future work

Move control-plane state to PostgreSQL/object storage, add OIDC/RBAC and signed artifacts, evaluate
calibration and cost-sensitive thresholds, add shadow deployment/canary analysis, and run repeated
container benchmarks on declared reference hardware before making capacity claims.

## Documentation

- [Architecture, data lineage, and lifecycle](docs/architecture.md)
- [Model card](docs/model-card.md) · [Data card](docs/data-card.md)
- [Runbook](docs/runbook.md) · [Monitoring guide](docs/monitoring.md)
- [Rollback procedure](docs/rollback.md) · [Release process](docs/release.md)
- [Technical report](docs/technical-report.md)
- [Interview talking points, CV bullets, LinkedIn copy, and pitches](docs/career-materials.md)
