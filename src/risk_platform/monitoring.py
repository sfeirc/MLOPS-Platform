from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .database import connect
from .metrics import binary_metrics
from .util import atomic_json, canonical_json, utc_now

MONITORED_NUMERIC = [
    "age",
    "annual_income",
    "debt",
    "credit_history_months",
    "late_payments_12m",
    "utilization",
]
MONITORED_CATEGORICAL = ["employment_type", "region"]


class MonitorStore:
    def __init__(self, database: Path) -> None:
        self.database = database

    def log_prediction(
        self,
        *,
        model_version: int,
        latency_ms: float,
        prediction: int | None,
        confidence: float | None,
        status: str,
        features: dict[str, Any] | None,
        actual_label: int | None = None,
        request_id: str | None = None,
    ) -> str:
        request_id = request_id or uuid.uuid4().hex
        with connect(self.database) as connection:
            connection.execute(
                """INSERT INTO inference_events
                (request_id,created_at,model_version,latency_ms,prediction,confidence,status,features_json,actual_label)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    request_id,
                    utc_now(),
                    model_version,
                    latency_ms,
                    prediction,
                    confidence,
                    status,
                    canonical_json(features) if features else None,
                    actual_label,
                ),
            )
        return request_id

    def add_label(self, request_id: str, label: int) -> None:
        with connect(self.database) as connection:
            cursor = connection.execute(
                "UPDATE inference_events SET actual_label=? WHERE request_id=?", (label, request_id)
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Unknown request_id {request_id}")

    def event(
        self, event_type: str, severity: str, model_version: int | None, payload: dict[str, Any]
    ) -> None:
        with connect(self.database) as connection:
            connection.execute(
                "INSERT INTO monitoring_events(created_at,event_type,severity,model_version,payload_json) VALUES (?,?,?,?,?)",
                (utc_now(), event_type, severity, model_version, canonical_json(payload)),
            )

    def recent_frame(self, model_version: int, limit: int = 1000) -> pd.DataFrame:
        with connect(self.database) as connection:
            rows = connection.execute(
                "SELECT * FROM inference_events WHERE model_version=? AND status='ok' ORDER BY id DESC LIMIT ?",
                (model_version, limit),
            ).fetchall()
        values: list[dict[str, Any]] = []
        for row in reversed(rows):
            item = json.loads(row["features_json"])
            item["prediction"] = row["prediction"]
            item["confidence"] = row["confidence"]
            item["actual_label"] = row["actual_label"]
            values.append(item)
        return pd.DataFrame(values)

    def summary(self) -> dict[str, Any]:
        with connect(self.database) as connection:
            inference = connection.execute(
                """SELECT COUNT(*) requests,
                    SUM(CASE WHEN status!='ok' THEN 1 ELSE 0 END) errors,
                    AVG(latency_ms) avg_latency_ms,
                    AVG(prediction) prediction_rate,
                    AVG(confidence) avg_confidence
                    FROM inference_events"""
            ).fetchone()
            events = connection.execute(
                "SELECT * FROM monitoring_events ORDER BY id DESC LIMIT 20"
            ).fetchall()
            recent = connection.execute(
                "SELECT latency_ms,features_json FROM inference_events "
                "WHERE status='ok' ORDER BY id DESC LIMIT 1000"
            ).fetchall()
        summary = dict(inference) if inference else {}
        summary["error_rate"] = (
            float(summary["errors"] / summary["requests"]) if summary.get("requests") else 0.0
        )
        summary["events"] = [
            {**dict(row), "payload": json.loads(row["payload_json"])} for row in events
        ]
        if recent:
            summary["p95_latency_ms"] = float(
                np.percentile([float(row["latency_ms"]) for row in recent], 95)
            )
            feature_frame = pd.DataFrame(
                [json.loads(row["features_json"]) for row in recent if row["features_json"]]
            )
            summary["feature_distributions"] = {
                "numeric": {
                    column: {
                        "mean": float(feature_frame[column].astype(float).mean()),
                        "p05": float(feature_frame[column].astype(float).quantile(0.05)),
                        "p95": float(feature_frame[column].astype(float).quantile(0.95)),
                    }
                    for column in MONITORED_NUMERIC
                    if column in feature_frame
                },
                "categorical": {
                    column: _category_proportions(feature_frame[column].astype(str))
                    for column in MONITORED_CATEGORICAL
                    if column in feature_frame
                },
            }
        else:
            summary["p95_latency_ms"] = None
            summary["feature_distributions"] = {"numeric": {}, "categorical": {}}
        return summary


def build_reference_profile(
    frame: pd.DataFrame, probability: np.ndarray, path: Path
) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "rows": len(frame),
        "numeric": {},
        "categorical": {},
        "prediction": {},
    }
    for column in MONITORED_NUMERIC:
        values = frame[column].astype(float).to_numpy()
        edges = _quantile_edges(values, 10)
        profile["numeric"][column] = {
            "edges": edges.tolist(),
            "proportions": _histogram_proportions(values, edges).tolist(),
            "sample": values[: min(2000, len(values))].tolist(),
        }
    for column in MONITORED_CATEGORICAL:
        profile["categorical"][column] = _category_proportions(frame[column].astype(str))
    prediction_edges = np.linspace(0, 1, 11)
    profile["prediction"] = {
        "edges": prediction_edges.tolist(),
        "proportions": _histogram_proportions(probability, prediction_edges).tolist(),
        "mean": float(probability.mean()),
    }
    atomic_json(path, profile)
    return profile


def detect_drift(
    reference: dict[str, Any],
    current: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    if current.empty:
        raise ValueError("Drift detection requires at least one observation")
    metrics: dict[str, Any] = {"numeric": {}, "categorical": {}, "prediction": {}}
    signals: list[dict[str, Any]] = []
    for column, baseline in reference["numeric"].items():
        current_values = current[column].astype(float).to_numpy()
        edges = np.asarray(baseline["edges"], dtype=float)
        observed = _histogram_proportions(current_values, edges)
        psi = population_stability_index(np.asarray(baseline["proportions"]), observed)
        ks = ks_statistic(np.asarray(baseline["sample"]), current_values)
        metrics["numeric"][column] = {"psi": psi, "ks": ks}
        if psi >= float(config["psi_warning"]) or ks >= float(config["ks_threshold"]):
            signals.append({"feature": column, "psi": psi, "ks": ks})
    for column, baseline in reference["categorical"].items():
        observed_categories = _category_proportions(current[column].astype(str))
        categories = sorted(set(baseline) | set(observed_categories))
        psi = population_stability_index(
            np.array([baseline.get(value, 0.0) for value in categories]),
            np.array([observed_categories.get(value, 0.0) for value in categories]),
        )
        metrics["categorical"][column] = {"psi": psi}
        if psi >= float(config["psi_warning"]):
            signals.append({"feature": column, "psi": psi})
    probability = current["confidence"].astype(float).to_numpy()
    observed_prediction = _histogram_proportions(
        probability, np.asarray(reference["prediction"]["edges"])
    )
    prediction_psi = population_stability_index(
        np.asarray(reference["prediction"]["proportions"]), observed_prediction
    )
    metrics["prediction"] = {"psi": prediction_psi, "mean": float(probability.mean())}
    if prediction_psi >= float(config["psi_warning"]):
        signals.append({"feature": "prediction_confidence", "psi": prediction_psi})
    critical = any(item.get("psi", 0.0) >= float(config["psi_critical"]) for item in signals)
    return {
        "status": "critical" if critical else "warning" if signals else "healthy",
        "rows": len(current),
        "signals": signals,
        "metrics": metrics,
        "statistics": {
            "psi": "sum((current-reference)*ln(current/reference)) over fixed baseline bins; epsilon=1e-6",
            "ks": "maximum absolute difference between two empirical cumulative distributions",
        },
        "created_at": utc_now(),
    }


def detect_concept_drift(
    frame: pd.DataFrame, baseline_pr_auc: float, threshold: float = 0.05
) -> dict[str, Any]:
    labelled = frame.dropna(subset=["actual_label"])
    if len(labelled) < 100:
        return {"status": "insufficient_labels", "labelled_rows": len(labelled), "minimum": 100}
    metrics = binary_metrics(labelled["actual_label"].to_numpy(), labelled["confidence"].to_numpy())
    degradation = baseline_pr_auc - metrics["pr_auc"]
    return {
        "status": "alert" if degradation >= threshold else "healthy",
        "labelled_rows": len(labelled),
        "baseline_pr_auc": baseline_pr_auc,
        "current_pr_auc": metrics["pr_auc"],
        "degradation": degradation,
        "threshold": threshold,
    }


def population_stability_index(reference: np.ndarray, current: np.ndarray) -> float:
    epsilon = 1e-6
    reference = np.clip(reference.astype(float), epsilon, None)
    current = np.clip(current.astype(float), epsilon, None)
    reference /= reference.sum()
    current /= current.sum()
    return float(np.sum((current - reference) * np.log(current / reference)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    reference = np.sort(reference.astype(float))
    current = np.sort(current.astype(float))
    combined = np.sort(np.concatenate((reference, current)))
    reference_cdf = np.searchsorted(reference, combined, side="right") / len(reference)
    current_cdf = np.searchsorted(current, combined, side="right") / len(current)
    return float(np.max(np.abs(reference_cdf - current_cdf)))


def _quantile_edges(values: np.ndarray, bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    edges[0] = -math.inf
    edges[-1] = math.inf
    return edges


def _histogram_proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    return np.asarray(counts / max(counts.sum(), 1), dtype=np.float64)


def _category_proportions(values: pd.Series) -> dict[str, float]:
    counts = values.value_counts(normalize=True)
    return {str(key): float(value) for key, value in counts.items()}
