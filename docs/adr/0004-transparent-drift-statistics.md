# ADR-0004: Transparent PSI and KS drift statistics

Status: accepted

## Context

Drift must be explainable and must not be reduced to an opaque library alert.

## Decision

Implement PSI using fixed baseline quantile bins and empirical two-sample KS directly. Monitor prediction
confidence too; use delayed labels and PR-AUC degradation separately for concept/performance drift.

## Alternatives considered

- One drift library call: quick but obscures bins, smoothing, thresholds, and interpretation.
- KL divergence: asymmetric and fragile with zero-density bins.
- Only hypothesis-test p-values: sample-size sensitive and does not express practical effect size.

## Advantages

Auditable formulas, complementary binned/rank views, deterministic tests, and no drift dependency.

## Disadvantages

Thresholds and windows are hand-configured; no seasonality, multiple-testing correction, or uncertainty band.

## Consequences

Alerts indicate change, never model failure by themselves. Promotion remains gated on labelled evaluation.

