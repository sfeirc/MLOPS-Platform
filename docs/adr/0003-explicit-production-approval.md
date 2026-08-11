# ADR-0003: Explicit approval after automated gates

Status: accepted

## Context

A higher aggregate metric can violate latency, false-positive, fairness, evidence-size, or risk policy.

## Decision

Automated gates may move candidate to staging. A distinct explicit action with actor and reason is required
for production. Any failed gate archives the candidate.

## Alternatives considered

- Auto-promote on PR-AUC: fast but unsafe and one-dimensional.
- Auto-promote when all gates pass: safer, but still removes accountable review for high-impact change.
- Fully manual evaluation: accountable but slow, inconsistent, and difficult to reproduce.

## Advantages

Repeatable evidence plus human accountability; promotion and rejection reasons are auditable.

## Disadvantages

Slower releases and a need for reviewer availability, RBAC, escalation, and approval SLOs in production.

## Consequences

The retraining controller can stop at `awaiting_approval`. Approval bypass is intentionally absent.

