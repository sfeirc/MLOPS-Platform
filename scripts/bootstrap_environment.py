from __future__ import annotations

import argparse
import os
from pathlib import Path

from risk_platform.data import DataValidator, generate_credit_data, persist_versioned_dataset
from risk_platform.deployment import DeploymentManager
from risk_platform.gates import evaluate_candidate
from risk_platform.registry import ModelRegistry
from risk_platform.settings import Paths, load_config
from risk_platform.training import train_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an explicitly approved initial deployment")
    parser.add_argument("--environment", choices=("staging", "production"), required=True)
    args = parser.parse_args()
    root = Path(os.environ.get("SENTINEL_ROOT", Path.cwd())).resolve()
    runtime = Path(os.environ.get("SENTINEL_RUNTIME", root / "runtime")).resolve()
    paths = Paths.from_root(root, runtime)
    deployment_path = paths.deployments / f"{args.environment}.json"
    if deployment_path.exists():
        print(f"existing {args.environment} deployment retained")
        return
    config = load_config(root, args.environment)
    data = generate_credit_data(12000, int(config["seed"]))
    dataset = persist_versioned_dataset(data, paths.data, DataValidator())
    candidate = train_candidate(dataset, paths, config)
    report = evaluate_candidate(
        candidate_version=candidate.model_version,
        candidate_artifact=candidate.artifact_path,
        validation=candidate.validation_frame,
        quality_config=config["quality_gates"],
        report_path=paths.reports / "bootstrap-evaluation.json",
    )
    if not report.passed:
        failed = [gate.name for gate in report.gates if not gate.passed]
        raise RuntimeError(f"Bootstrap blocked by gates: {failed}")
    manager = DeploymentManager(paths, ModelRegistry(paths.database))
    manager.deploy(
        candidate.model_version,
        "staging",
        actor="bootstrap-controller",
        approval_reason="recorded bootstrap gates passed",
    )
    if args.environment == "production":
        manager.deploy(
            candidate.model_version,
            "production",
            actor="explicit-bootstrap-approver",
            approval_reason="explicit bootstrap initialization approval",
        )
    print(f"created {args.environment} deployment for model v{candidate.model_version}")


if __name__ == "__main__":
    main()
