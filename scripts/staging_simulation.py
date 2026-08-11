from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from risk_platform.api import create_app
from risk_platform.data import DataValidator, generate_credit_data, persist_versioned_dataset
from risk_platform.deployment import DeploymentManager
from risk_platform.gates import evaluate_candidate
from risk_platform.registry import ModelRegistry
from risk_platform.settings import Paths, load_config
from risk_platform.training import train_candidate


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root, "staging")
    with TemporaryDirectory(prefix="sentinel-staging-") as temporary:
        paths = Paths.from_root(root, Path(temporary))
        data = generate_credit_data(12000, int(config["seed"]))
        dataset = persist_versioned_dataset(data, paths.data, DataValidator())
        candidate = train_candidate(dataset, paths, config)
        report = evaluate_candidate(
            candidate_version=candidate.model_version,
            candidate_artifact=candidate.artifact_path,
            validation=candidate.validation_frame,
            quality_config=config["quality_gates"],
            report_path=paths.reports / "evaluation.json",
        )
        if not report.passed:
            raise RuntimeError("Staging candidate failed gates")
        DeploymentManager(paths, ModelRegistry(paths.database)).deploy(
            candidate.model_version,
            "staging",
            actor="ci",
            approval_reason="CI staging simulation gates passed",
        )
        with TestClient(create_app(paths, "staging")) as client:
            if client.get("/ready").status_code != 200:
                raise RuntimeError("Staging service failed readiness")
            record = data.drop(columns=["defaulted"]).iloc[0].to_dict()
            client.post("/predict", json=record).raise_for_status()
    print("staging deployment simulation passed")


if __name__ == "__main__":
    main()
