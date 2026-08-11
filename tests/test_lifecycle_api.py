from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from risk_platform.api import create_app
from risk_platform.data import DataValidator, generate_credit_data, persist_versioned_dataset
from risk_platform.deployment import DeploymentError, DeploymentManager
from risk_platform.gates import evaluate_candidate
from risk_platform.registry import ModelRegistry
from risk_platform.settings import Paths
from risk_platform.training import TrainingResult, train_candidate


def _bootstrap(paths: Paths, config: dict[str, object]) -> TrainingResult:
    frame = generate_credit_data(12000, int(config["seed"]))
    dataset = persist_versioned_dataset(frame, paths.data, DataValidator())
    result = train_candidate(dataset, paths, config)
    report = evaluate_candidate(
        candidate_version=result.model_version,
        candidate_artifact=result.artifact_path,
        validation=result.validation_frame,
        quality_config=config["quality_gates"],
        report_path=paths.reports / "gates.json",
    )
    assert report.passed
    registry = ModelRegistry(paths.database)
    manager = DeploymentManager(paths, registry)
    manager.deploy(result.model_version, "staging", actor="test", approval_reason="gates passed")
    manager.deploy(
        result.model_version, "production", actor="test-approver", approval_reason="approved"
    )
    return result


def test_api_exposes_required_operational_endpoints(
    paths: Paths, config: dict[str, object]
) -> None:
    result = _bootstrap(paths, config)
    record = generate_credit_data(1, 33).drop(columns=["defaulted"]).iloc[0].to_dict()
    with TestClient(create_app(paths)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["status"] == "ready"
        assert client.get("/model-info").json()["model_version"] == result.model_version
        response = client.post("/predict", json=record)
        assert response.status_code == 200
        assert response.json()["model_version"] == result.model_version
        assert "sentinel_requests_total" in client.get("/metrics").text
        assert "Sentinel MLOps" in client.get("/dashboard").text


def test_broken_artifact_cannot_replace_active_deployment(
    paths: Paths, config: dict[str, object]
) -> None:
    champion = _bootstrap(paths, config)
    candidate = train_candidate(
        persist_versioned_dataset(generate_credit_data(12000, 34), paths.data, DataValidator()),
        paths,
        config,
    )
    (candidate.artifact_path / "weights.npz").write_bytes(b"broken")
    before = json.loads((paths.deployments / "production.json").read_text(encoding="utf-8"))
    with pytest.raises(DeploymentError):
        DeploymentManager(paths, ModelRegistry(paths.database)).deploy(
            candidate.model_version, "staging", actor="test", approval_reason="must fail"
        )
    after = json.loads((paths.deployments / "production.json").read_text(encoding="utf-8"))
    assert after == before
    assert after["model_version"] == champion.model_version
