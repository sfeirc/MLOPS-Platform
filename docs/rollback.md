# Rollback procedure

1. Identify the current production version and most recent eligible archived version in `/model-info`
   and registry history.
2. Verify the target artifact checksums and review why it was archived.
3. Record incident ID, actor, and rollback reason.
4. Call `DeploymentManager.rollback(actor=..., reason=...)` from an authorized control-plane action.
5. The manager moves the target through staging, preflights the artifact, atomically replaces the
   production manifest, archives the current version, and records both transitions.
6. Restart/reload service instances, confirm `/ready`, `/model-info`, a known-good prediction, and
   Prometheus metrics.
7. Monitor errors, latency, and output distribution; retain incident evidence.

Rollback can fail safely if the archived artifact is missing or corrupt: the current deployment
manifest remains unchanged. Database and artifact backups are still required in a real deployment.

