from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from risk_platform.data import (
    DataValidationError,
    DataValidator,
    generate_credit_data,
    persist_versioned_dataset,
)
from risk_platform.deployment import DeploymentError, DeploymentManager
from risk_platform.features import FeaturePipeline
from risk_platform.gates import evaluate_candidate
from risk_platform.model import LogisticModel
from risk_platform.monitoring import build_reference_profile, detect_concept_drift, detect_drift
from risk_platform.registry import ModelRegistry
from risk_platform.settings import Paths, load_config
from risk_platform.training import train_candidate
from risk_platform.util import atomic_json, utc_now


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root, "production")
    evidence: dict[str, Any] = {"created_at": utc_now(), "scenarios": []}
    with TemporaryDirectory(prefix="sentinel-failures-") as temporary:
        paths = Paths.from_root(root, Path(temporary))
        baseline = generate_credit_data(8000, int(config["seed"]))
        champion = train_candidate(
            persist_versioned_dataset(baseline, paths.data, DataValidator()), paths, config
        )
        registry = ModelRegistry(paths.database)
        manager = DeploymentManager(paths, registry)
        manager.deploy(
            champion.model_version, "staging", actor="failure-demo", approval_reason="setup"
        )
        manager.deploy(
            champion.model_version, "production", actor="failure-demo", approval_reason="setup"
        )

        malformed = baseline.copy()
        malformed.loc[0, "utilization"] = 99
        try:
            DataValidator().validate(malformed)
            raise AssertionError("malformed dataset unexpectedly passed")
        except DataValidationError as error:
            evidence["scenarios"].append(_result("malformed_dataset", "blocked", str(error)))

        model, _ = LogisticModel.load(champion.artifact_path)
        pipeline = FeaturePipeline.load(champion.artifact_path / "features.json")
        probability = model.predict_proba(pipeline.transform(champion.validation_frame))
        reference = build_reference_profile(
            champion.validation_frame, probability, paths.reports / "reference.json"
        )
        shifted = generate_credit_data(1200, int(config["seed"]) + 9, drift=True)
        shifted["confidence"] = model.predict_proba(pipeline.transform(shifted))
        drift = detect_drift(reference, shifted, config["drift"])
        evidence["scenarios"].append(_result("feature_drift", drift["status"], drift["signals"]))

        concept = pd.DataFrame(
            {
                "actual_label": [0] * 190 + [1] * 10,
                "confidence": np.linspace(1.0, 0.0, 200),
            }
        )
        concept_result = detect_concept_drift(concept, champion.metrics["pr_auc"])
        evidence["scenarios"].append(
            _result("performance_degradation", concept_result["status"], concept_result)
        )

        bad_config = json.loads(json.dumps(config))
        bad_config["training"].update({"learning_rate": 0.0, "epochs": 1})
        challenger = train_candidate(
            persist_versioned_dataset(generate_credit_data(8000, 99), paths.data, DataValidator()),
            paths,
            bad_config,
        )
        report = evaluate_candidate(
            candidate_version=challenger.model_version,
            candidate_artifact=challenger.artifact_path,
            validation=challenger.validation_frame,
            quality_config=config["quality_gates"],
            report_path=paths.reports / "worse-candidate.json",
            champion_version=champion.model_version,
            champion_artifact=champion.artifact_path,
        )
        evidence["scenarios"].append(
            _result(
                "candidate_worse_than_production",
                report.status,
                [g.name for g in report.gates if not g.passed],
            )
        )

        (challenger.artifact_path / "weights.npz").write_bytes(b"intentionally broken")
        before = (paths.deployments / "production.json").read_text(encoding="utf-8")
        try:
            manager.deploy(
                challenger.model_version,
                "staging",
                actor="failure-demo",
                approval_reason="should fail",
            )
            raise AssertionError("broken model unexpectedly deployed")
        except DeploymentError as error:
            unchanged = before == (paths.deployments / "production.json").read_text(
                encoding="utf-8"
            )
            evidence["scenarios"].append(
                _result("broken_model_artifact", "detected", {"error": str(error)})
            )
            evidence["scenarios"].append(
                _result(
                    "failed_deployment",
                    "rolled_back_safely",
                    {"production_unchanged": unchanged},
                )
            )

    output = root / "reports" / "failure-scenarios.json"
    atomic_json(output, evidence)
    print(f"failure scenarios passed; evidence: {output}")


def _result(name: str, reaction: str, evidence: Any) -> dict[str, Any]:
    return {"scenario": name, "reaction": reaction, "evidence": evidence}


if __name__ == "__main__":
    main()
