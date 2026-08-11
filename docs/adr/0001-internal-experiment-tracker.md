# ADR-0001: Minimal internal experiment tracker

Status: accepted

## Context

Runs must capture code, data, features, parameters, metrics, environment, duration, and artifacts.

## Decision

Implement a narrow SQLite tracker whose schema and writes are visible in the repository.

## Alternatives considered

- MLflow: mature UI and ecosystem, but adds service/configuration weight and hides less educational logic.
- JSON-only logs: simple, but weak for concurrent queries and cross-run relationships.

## Advantages

Zero external service for the demo, transactional metadata, inspectable lineage, and easy testing.

## Disadvantages

No distributed coordination, remote artifact store, authentication, rich UI, or MLflow compatibility.

## Consequences

SQLite is suitable only for this single-node reference. A production migration needs schema/version
management and an adapter to PostgreSQL plus object storage or a managed tracking system.

