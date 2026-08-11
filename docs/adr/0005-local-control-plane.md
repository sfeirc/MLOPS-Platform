# ADR-0005: SQLite and filesystem local control plane

Status: accepted for reference scope

## Context

The demo must run with one command and no cloud credentials while preserving transactions and artifacts.

## Decision

Use SQLite WAL for metadata/events and local files for datasets, artifacts, reports, and deployments.

## Alternatives considered

- PostgreSQL plus object storage: stronger operational model but requires external configuration.
- In-memory state: easy but loses auditability and restart behavior.
- Kubernetes-native CRDs: declarative but adds a cluster and substantial unrelated machinery.

## Advantages

Self-contained, queryable, deterministic, inexpensive, and easy to inspect.

## Disadvantages

Single-node availability, write contention, weak tenancy, no remote durability, and poor horizontal scaling.

## Consequences

Benchmark tail latency includes synchronous SQLite writes and shows saturation. Production should decouple
telemetry and migrate control state before scale claims.

