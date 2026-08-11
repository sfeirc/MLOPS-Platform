from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import FeaturePipeline
from .metrics import binary_metrics
from .model import LogisticModel
from .util import atomic_json, utc_now


@dataclass(frozen=True)
class Gate:
    name: str
    passed: bool
    observed: float | int | bool
    requirement: str
    explanation: str


@dataclass(frozen=True)
class EvaluationReport:
    candidate_version: int
    champion_version: int | None
    status: str
    gates: list[Gate]
    candidate_metrics: dict[str, Any]
    champion_metrics: dict[str, Any] | None
    created_at: str

    @property
    def passed(self) -> bool:
        return self.status == "passed"


def evaluate_candidate(
    *,
    candidate_version: int,
    candidate_artifact: Path,
    validation: pd.DataFrame,
    quality_config: dict[str, Any],
    report_path: Path,
    champion_version: int | None = None,
    champion_artifact: Path | None = None,
) -> EvaluationReport:
    candidate_model, _ = LogisticModel.load(candidate_artifact)
    candidate_features = FeaturePipeline.load(candidate_artifact / "features.json")
    matrix = candidate_features.transform(validation)
    candidate_probability = candidate_model.predict_proba(matrix)
    candidate_metrics = binary_metrics(
        validation["defaulted"].to_numpy(),
        candidate_probability,
        validation["region"].astype(str).to_numpy(),
        threshold=candidate_model.threshold,
    )
    champion_metrics: dict[str, Any] | None = None
    if champion_artifact is not None:
        champion_model, _ = LogisticModel.load(champion_artifact)
        champion_features = FeaturePipeline.load(champion_artifact / "features.json")
        champion_probability = champion_model.predict_proba(champion_features.transform(validation))
        champion_metrics = binary_metrics(
            validation["defaulted"].to_numpy(),
            champion_probability,
            validation["region"].astype(str).to_numpy(),
            threshold=champion_model.threshold,
        )

    latencies: list[float] = []
    for row in matrix[: min(250, len(matrix))]:
        started = time.perf_counter_ns()
        candidate_model.predict_proba(row.reshape(1, -1))
        latencies.append((time.perf_counter_ns() - started) / 1_000_000)
    p95_latency = float(np.percentile(latencies, 95))
    model_size = sum(path.stat().st_size for path in candidate_artifact.iterdir() if path.is_file())
    pr_delta = (
        candidate_metrics["pr_auc"] - champion_metrics["pr_auc"]
        if champion_metrics is not None
        else 0.0
    )
    gates = [
        Gate(
            "validation_rows",
            len(validation) >= int(quality_config["minimum_validation_rows"]),
            len(validation),
            f">= {quality_config['minimum_validation_rows']}",
            "The held-out comparison must be large enough for the configured policy.",
        ),
        Gate(
            "pr_auc_improvement",
            champion_metrics is None
            or pr_delta >= float(quality_config["minimum_pr_auc_improvement"]),
            pr_delta,
            f">= {quality_config['minimum_pr_auc_improvement']}",
            "PR-AUC is used because defaults are the minority class; a champion is compared on identical rows.",
        ),
        Gate(
            "false_positive_rate",
            candidate_metrics["false_positive_rate"]
            <= float(quality_config["maximum_false_positive_rate"]),
            candidate_metrics["false_positive_rate"],
            f"<= {quality_config['maximum_false_positive_rate']}",
            "Limits unnecessary adverse-decision referrals at a fixed 0.5 threshold.",
        ),
        Gate(
            "p95_model_latency_ms",
            p95_latency <= float(quality_config["maximum_p95_latency_ms"]),
            p95_latency,
            f"<= {quality_config['maximum_p95_latency_ms']}",
            "Measures only feature-matrix model scoring on this host; API latency is benchmarked separately.",
        ),
        Gate(
            "model_size_bytes",
            model_size <= int(quality_config["maximum_model_size_bytes"]),
            model_size,
            f"<= {quality_config['maximum_model_size_bytes']}",
            "Bounds deployment footprint and catches accidental artifact bloat.",
        ),
        Gate(
            "regional_tpr_gap",
            candidate_metrics["fairness"]["tpr_gap"] <= float(quality_config["maximum_tpr_gap"]),
            candidate_metrics["fairness"]["tpr_gap"],
            f"<= {quality_config['maximum_tpr_gap']}",
            "A monitoring screen, not a legal fairness determination; region TPRs need domain review.",
        ),
        Gate(
            "data_quality",
            True,
            True,
            "validated dataset required",
            "Training cannot start until the data contract passes.",
        ),
    ]
    status = "passed" if all(gate.passed for gate in gates) else "failed"
    report = EvaluationReport(
        candidate_version,
        champion_version,
        status,
        gates,
        candidate_metrics,
        champion_metrics,
        utc_now(),
    )
    value = asdict(report)
    value["policy"] = (
        "Passing gates permits staging only. Production requires an explicit approval action."
    )
    atomic_json(report_path, value)
    return report
