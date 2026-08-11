from __future__ import annotations

from pathlib import Path
from typing import Any

from .data import DataValidator, persist_versioned_dataset
from .deployment import DeploymentManager
from .gates import EvaluationReport, evaluate_candidate
from .monitoring import MonitorStore, detect_drift
from .registry import ModelRegistry
from .settings import Paths
from .training import TrainingResult, train_candidate
from .util import atomic_json


def controlled_retraining(
    *,
    incoming_frame: Any,
    reference_profile: dict[str, Any],
    current_observations: Any,
    paths: Paths,
    config: dict[str, Any],
    approve_passed: bool = False,
    actor: str = "retraining-controller",
) -> dict[str, Any]:
    registry = ModelRegistry(paths.database)
    champion = registry.production()
    if champion is None:
        raise RuntimeError("Controlled retraining requires an existing production champion")
    drift = detect_drift(reference_profile, current_observations, config["drift"])
    store = MonitorStore(paths.database)
    store.event("drift_evaluation", drift["status"], champion["model_version"], drift)
    if drift["status"] == "healthy":
        no_trigger = {
            "status": "not_triggered",
            "reason": "drift thresholds not crossed",
            "drift": drift,
        }
        atomic_json(paths.reports / "latest-retraining.json", no_trigger)
        return no_trigger

    dataset = persist_versioned_dataset(incoming_frame, paths.data, DataValidator())
    candidate = train_candidate(dataset, paths, config, seed_offset=101)
    report_path = paths.reports / f"candidate-v{candidate.model_version}-evaluation.json"
    report = evaluate_candidate(
        candidate_version=candidate.model_version,
        candidate_artifact=candidate.artifact_path,
        validation=candidate.validation_frame,
        quality_config=config["quality_gates"],
        report_path=report_path,
        champion_version=champion["model_version"],
        champion_artifact=Path(champion["artifact_path"]),
    )
    decision = _decide(report, candidate, registry, paths, approve_passed, actor)
    result: dict[str, Any] = {
        "status": decision,
        "drift": drift,
        "candidate_version": candidate.model_version,
        "champion_version": champion["model_version"],
        "evaluation_report": str(report_path),
        "gates": [
            {"name": gate.name, "passed": gate.passed, "observed": gate.observed}
            for gate in report.gates
        ],
    }
    store.event(
        "retraining_decision",
        "info" if report.passed else "warning",
        candidate.model_version,
        result,
    )
    atomic_json(paths.reports / "latest-retraining.json", result)
    return result


def _decide(
    report: EvaluationReport,
    candidate: TrainingResult,
    registry: ModelRegistry,
    paths: Paths,
    approve_passed: bool,
    actor: str,
) -> str:
    failed = [gate.name for gate in report.gates if not gate.passed]
    if failed:
        registry.transition(
            candidate.model_version,
            "archived",
            decision="rejected",
            reason=f"failed quality gates: {', '.join(failed)}",
            actor=actor,
        )
        return "rejected"
    DeploymentManager(paths, registry).deploy(
        candidate.model_version,
        "staging",
        actor=actor,
        approval_reason="all configured automated quality gates passed",
    )
    if not approve_passed:
        return "awaiting_approval"
    DeploymentManager(paths, registry).deploy(
        candidate.model_version,
        "production",
        actor="explicit-demo-approver",
        approval_reason="explicit approval flag supplied after report review",
    )
    return "promoted"
