from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import ALLOWED_EMPLOYMENT, ALLOWED_REGIONS
from .util import atomic_json

FEATURE_PIPELINE_VERSION = "credit-features-v1.0.0"
NUMERIC_INPUTS = [
    "age",
    "annual_income",
    "debt",
    "credit_history_months",
    "late_payments_12m",
    "utilization",
]


@dataclass
class FeaturePipeline:
    means: dict[str, float]
    scales: dict[str, float]
    feature_names: list[str]
    version: str = FEATURE_PIPELINE_VERSION

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "FeaturePipeline":
        numeric = _numeric_features(frame)
        means = {column: float(numeric[column].mean()) for column in numeric}
        scales = {column: max(float(numeric[column].std(ddof=0)), 1e-8) for column in numeric}
        names = list(numeric.columns)
        names.extend(f"employment_type={value}" for value in sorted(ALLOWED_EMPLOYMENT))
        names.extend(f"region={value}" for value in sorted(ALLOWED_REGIONS))
        return cls(means, scales, names)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        numeric = _numeric_features(frame)
        columns = [((numeric[name] - self.means[name]) / self.scales[name]).to_numpy() for name in numeric]
        for value in sorted(ALLOWED_EMPLOYMENT):
            columns.append((frame["employment_type"].astype(str) == value).astype(float).to_numpy())
        for value in sorted(ALLOWED_REGIONS):
            columns.append((frame["region"].astype(str) == value).astype(float).to_numpy())
        result = np.column_stack(columns).astype(np.float64)
        if not np.isfinite(result).all():
            raise ValueError("Feature pipeline produced non-finite values")
        return result

    def transform_record(self, record: dict[str, Any]) -> np.ndarray:
        return self.transform(pd.DataFrame([record]))

    def save(self, path: Path, *, dataset_version: str) -> None:
        atomic_json(
            path,
            {
                "version": self.version,
                "means": self.means,
                "scales": self.scales,
                "feature_names": self.feature_names,
                "lineage": {
                    "source_dataset_version": dataset_version,
                    "raw_inputs": NUMERIC_INPUTS + ["employment_type", "region"],
                    "derived": {
                        "debt_to_income": "debt / max(annual_income, 1)",
                        "history_to_age": "credit_history_months / max((age-18)*12, 12)",
                    },
                    "encoding": "fixed sorted one-hot categories",
                    "normalization": "training-set population mean and standard deviation",
                },
            },
        )

    @classmethod
    def load(cls, path: Path) -> "FeaturePipeline":
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        if value["version"] != FEATURE_PIPELINE_VERSION:
            raise ValueError(f"Unsupported feature pipeline version {value['version']}")
        return cls(value["means"], value["scales"], value["feature_names"], value["version"])


def _numeric_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame[NUMERIC_INPUTS].astype(float).copy()
    result["debt_to_income"] = result["debt"] / result["annual_income"].clip(lower=1.0)
    result["history_to_age"] = result["credit_history_months"] / ((result["age"] - 18) * 12).clip(lower=12.0)
    return result

