# ADR-0002: Shared deterministic feature artifact

Status: accepted

## Context

Duplicated batch and online transformation logic creates training-serving skew.

## Decision

Fit, serialize, checksum, and load one `FeaturePipeline` implementation for training and record inference.
Use fixed category ordering and saved training means/scales. Exclude region from scoring, retain it for slices.

## Alternatives considered

- Separate SQL and API features: operationally common but requires equivalence infrastructure.
- Managed feature store: useful at organizational scale but excessive for a self-contained demo.
- Scikit-learn pipeline: robust, but would hide the lineage and encoding mechanics being demonstrated.

## Advantages

Determinism, direct equivalence tests, explicit lineage, and no feature-store dependency.

## Disadvantages

No online feature freshness, point-in-time joins, distributed computation, or schema evolution framework.

## Consequences

Feature changes require a version bump and compatibility review; existing artifacts remain loadable only
while their declared format is supported.

