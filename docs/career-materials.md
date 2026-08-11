# Recruiter and interview materials

## Interview talking points

- Why automated gates authorize staging but never production.
- How a single serialized feature implementation prevents training-serving skew.
- Why PSI and KS are complementary, and why neither proves performance degradation.
- How checksum preflight plus atomic manifests preserve the champion during failed deployments.
- What the concurrency benchmark reveals about synchronous telemetry and tail latency.
- Why region was excluded from scoring but retained as a monitoring slice.
- Which single-node components would be replaced first in a real platform and why.

## Three CV bullets

- Built a full MLOps reference lifecycle spanning versioned/validated data, deterministic features,
  experiment lineage, model registry, governed deployment, FastAPI serving, monitoring, and rollback.
- Implemented transparent PSI/KS drift detection and controlled retraining with seven champion/challenger
  gates; demonstrated rejection of a higher-PR-AUC model without changing the production champion.
- Created reproducible API benchmarks with raw measurements and host metadata; measured 110.97 req/s
  and 463.68 ms p95 at concurrency 16, identifying single-process synchronous telemetry saturation.

## LinkedIn project description

I built Sentinel MLOps, a single-node reference platform that demonstrates the parts of ML delivery
often hidden between a notebook and an endpoint: strict data contracts, deterministic shared features,
experiment lineage, lifecycle-aware registry, explicit approval, artifact-safe deployment, inference
telemetry, transparent PSI/KS drift detection, delayed-label performance monitoring, and controlled
retraining. In the reproducible demo, a shifted population raises a critical alert and creates a
challenger; despite slightly higher PR-AUC, independent sample-size and fairness gates reject it while
production remains on the champion. All reported performance numbers include raw measurements,
configuration, software/hardware metadata, and caveats.

## 30-second pitch

Sentinel is a compact internal MLOps platform, not a notebook pipeline. It versions and validates data,
serializes one feature path for training and inference, tracks every run, governs candidate-to-production
state, serves through FastAPI, and detects data and delayed-label drift. The killer demo shifts the live
population, triggers retraining, then rejects a challenger even though PR-AUC improved because other
quality gates failed. Artifact checksums and atomic manifests prove the champion stays live.

## Two-minute technical pitch

The platform starts with content-addressed synthetic credit data and an explicit contract covering
schema, nulls, ranges, categories, duplicates, outliers, target balance, and checksums. Training fits a
versioned feature artifact and an inspectable NumPy logistic model; the experiment store records Git,
dataset, features, parameters, metrics, duration, environment, and artifacts. The registry constrains
candidate, staging, production, and archived transitions.

A candidate is evaluated against the champion on identical rows. Gates cover PR-AUC delta, false-positive
rate, validation size, model-scoring p95, artifact size, regional TPR gap, and data quality. Passing only
permits staging; production requires an explicit actor and reason. Deployment verifies checksums before
atomically swapping a manifest, so corrupt models cannot damage the active version.

The FastAPI service records request, error, latency, predictions, confidence, features, and model version.
I implemented fixed-bin PSI and empirical KS directly and support delayed labels for performance drift.
The demo sends normal then shifted traffic, detects critical drift, retrains, and rejects the challenger
while v1 remains active. Finally, the benchmark stores every request plus hardware/software metadata. It
also exposed a limitation: at concurrency 16 the single-process synchronous SQLite design reached only
110.97 requests/s with 463.68 ms p95, which points directly to the next architectural change.

