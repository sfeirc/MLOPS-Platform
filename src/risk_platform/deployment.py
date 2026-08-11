from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from .model import LogisticModel
from .registry import ModelRegistry
from .settings import Paths
from .util import atomic_json, sha256_file, utc_now


class DeploymentError(RuntimeError):
    pass


class DeploymentManager:
    def __init__(self, paths: Paths, registry: ModelRegistry) -> None:
        self.paths = paths
        self.registry = registry

    def deploy(
        self, version: int, environment: str, *, actor: str, approval_reason: str
    ) -> dict[str, Any]:
        record = self.registry.get(version)
        expected_state = "staging" if environment == "production" else "candidate"
        if record["state"] != expected_state:
            raise DeploymentError(
                f"Model {version} must be in {expected_state} before {environment} deployment; found {record['state']}"
            )
        artifact = Path(record["artifact_path"])
        try:
            _, model_manifest = LogisticModel.load(artifact)
            if sha256_file(artifact / "model.json") != record["artifact_sha256"]:
                raise ValueError("Registry manifest checksum mismatch")
        except (OSError, ValueError, json.JSONDecodeError) as error:
            raise DeploymentError(
                f"Artifact preflight failed; active deployment unchanged: {error}"
            ) from error
        deployment = {
            "environment": environment,
            "model_version": version,
            "artifact_path": str(artifact),
            "artifact_manifest_sha256": record["artifact_sha256"],
            "model_format": model_manifest["format"],
            "deployed_at": utc_now(),
            "actor": actor,
            "approval_reason": approval_reason,
        }
        atomic_json(self.paths.deployments / f"{environment}.json", deployment)
        if environment == "staging":
            self.registry.transition(
                version, "staging", decision="gates_passed", reason=approval_reason, actor=actor
            )
        else:
            self.registry.transition(
                version, "production", decision="approved", reason=approval_reason, actor=actor
            )
        return deployment

    def rollback(self, *, actor: str, reason: str) -> dict[str, Any]:
        current = self.registry.production()
        target = self.registry.rollback_target()
        self.registry.transition(
            target["model_version"],
            "staging",
            decision="rollback_requested",
            reason=reason,
            actor=actor,
        )
        deployment = self.deploy(
            target["model_version"], "production", actor=actor, approval_reason=reason
        )
        deployment["rolled_back_from"] = current["model_version"] if current else None
        atomic_json(self.paths.deployments / "production.json", deployment)
        return deployment


def load_deployment(paths: Paths, environment: str = "production") -> dict[str, Any]:
    path = paths.deployments / f"{environment}.json"
    if not path.is_file():
        raise DeploymentError(f"No {environment} deployment manifest exists")
    with path.open(encoding="utf-8") as handle:
        manifest = cast(dict[str, Any], json.load(handle))
    artifact = Path(manifest["artifact_path"])
    if sha256_file(artifact / "model.json") != manifest["artifact_manifest_sha256"]:
        raise DeploymentError("Deployed artifact manifest checksum changed")
    return manifest
