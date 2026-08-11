# ADR-0006: Checksum preflight and atomic manifests

Status: accepted

## Context

An incomplete or corrupt artifact must not replace the currently readable production deployment.

## Decision

Verify registry and model checksums, deserialize the artifact, then fsync and atomically replace a small
environment manifest. The service loads only the manifest target.

## Alternatives considered

- Copy artifacts in place: simple but readers can observe partial files.
- Database pointer only: transactional, but still needs artifact integrity and storage semantics.
- Container-per-model immutable image: strong boundary but slower and heavier for this local demonstration.

## Advantages

Small atomic cutover, explicit version identity, straightforward rollback, and safe broken-artifact failure.

## Disadvantages

Atomic replace assumes one filesystem; no signatures, remote replication, distributed rollout, or canary.

## Consequences

Multi-host production requires signed immutable artifacts and a coordinated deployment controller, but the
preflight/commit separation remains the governing pattern.

