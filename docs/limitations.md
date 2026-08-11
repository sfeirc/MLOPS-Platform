# Limitations and production deltas

| Area | Current reference | Production delta |
|---|---|---|
| Data | Synthetic CSV, local SHA-256 versions | Governed lake/object store, retention, access policy, source SLAs |
| Control state | SQLite | HA PostgreSQL or managed metadata service with migrations/backups |
| Artifacts | Local files and checksums | Versioned object store, signatures, encryption, immutability policy |
| Serving | One Uvicorn process | Autoscaling, gateway, TLS, OIDC/RBAC, rate limits, canary/shadow |
| Telemetry | Synchronous SQLite writes | Buffered durable event pipeline and observability backend |
| Fairness | Region TPR-gap screen | Protected-attribute governance, power analysis, legal/domain review |
| Drift | PSI/KS thresholds | Windowing strategy, seasonality, multiple-testing control, alert SLOs |
| Labels | Direct request-ID update | Governed label pipeline, reconciliation, quality and leakage controls |
| Release | Workflow artifacts | Signed provenance/SBOM, registry publication, environment promotion |
| Resilience | Atomic manifest, rollback logic | Replication, backup/restore drills, chaos and disaster-recovery tests |

