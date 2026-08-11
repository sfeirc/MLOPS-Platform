# Operations runbook

## Service checks

`/health` confirms process liveness. `/ready` confirms a checksum-verified deployment and loaded
feature/model artifacts. `/model-info` identifies the exact version. `/metrics` is Prometheus text.

## Readiness failure

1. Read the readiness error and deployment manifest.
2. Verify the referenced `model.json`, `weights.npz`, `features.json`, and checksums.
3. Do not overwrite the manifest manually. Run the rollback procedure if a prior version exists.
4. Preserve the rejected artifact and registry events for investigation.

## Elevated errors or latency

Check request validation failures separately from internal errors. Inspect recent p95, concurrency,
SQLite lock/IO behavior, host saturation, and model version. The committed benchmark shows the
single-process reference develops severe tail latency at concurrency 16; scale testing must precede
capacity decisions.

## Drift alert

Follow `docs/monitoring.md`. A drift alert is evidence of distribution change, not evidence that a
new model is better. Retaining the champion is the safe default when labels or sample size are weak.

## Corrupt incoming data

The pipeline exits with a combined list of contract violations before creating a training run.
Correct or quarantine the source; never relax the contract merely to complete a run.

