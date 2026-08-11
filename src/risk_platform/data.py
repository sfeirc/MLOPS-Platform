from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .util import atomic_json, sha256_file, utc_now

SCHEMA_VERSION = "credit-risk-v1"
REQUIRED_COLUMNS = {
    "customer_id",
    "age",
    "annual_income",
    "debt",
    "credit_history_months",
    "late_payments_12m",
    "utilization",
    "employment_type",
    "region",
    "defaulted",
}
ALLOWED_EMPLOYMENT = {"salaried", "self_employed", "contract", "unemployed"}
ALLOWED_REGIONS = {"north", "south", "east", "west"}


class DataValidationError(ValueError):
    """Raised when a dataset violates a declared data contract."""

    def __init__(self, violations: list[dict[str, Any]]) -> None:
        self.violations = violations
        summary = "; ".join(f"{item['check']}: {item['detail']}" for item in violations)
        super().__init__(f"Data validation failed with {len(violations)} violation(s): {summary}")


@dataclass(frozen=True)
class DatasetVersion:
    version: str
    schema_version: str
    path: str
    sha256: str
    rows: int
    columns: int
    created_at: str
    validation_report: str


class DataValidator:
    """Explicit validation rules; failures are collected and reported together."""

    def validate(self, frame: pd.DataFrame, *, allow_small: bool = False) -> dict[str, Any]:
        violations: list[dict[str, Any]] = []

        def fail(check: str, detail: str, count: int | None = None) -> None:
            item: dict[str, Any] = {"check": check, "detail": detail}
            if count is not None:
                item["count"] = count
            violations.append(item)

        missing_columns = sorted(REQUIRED_COLUMNS - set(frame.columns))
        extra_columns = sorted(set(frame.columns) - REQUIRED_COLUMNS)
        if missing_columns or extra_columns:
            fail("schema", f"missing={missing_columns}, unexpected={extra_columns}")
        if missing_columns:
            raise DataValidationError(violations)

        missing = frame[list(REQUIRED_COLUMNS)].isna().sum()
        for column, count in missing[missing > 0].items():
            fail("missing_values", f"{column} contains nulls", int(count))

        numeric_ranges = {
            "age": (18, 100),
            "annual_income": (5_000, 1_000_000),
            "debt": (0, 2_000_000),
            "credit_history_months": (0, 900),
            "late_payments_12m": (0, 12),
            "utilization": (0.0, 1.5),
            "defaulted": (0, 1),
        }
        for column, (low, high) in numeric_ranges.items():
            values = pd.to_numeric(frame[column], errors="coerce")
            invalid = values.isna() | (values < low) | (values > high)
            if invalid.any():
                fail(
                    "range_and_type",
                    f"{column} must be numeric in [{low}, {high}]",
                    int(invalid.sum()),
                )

        for column, allowed in (
            ("employment_type", ALLOWED_EMPLOYMENT),
            ("region", ALLOWED_REGIONS),
        ):
            unknown = sorted(set(frame[column].dropna().astype(str)) - allowed)
            if unknown:
                fail(
                    "category",
                    f"{column} has unknown values {unknown}",
                    int(frame[column].isin(unknown).sum()),
                )

        duplicate_ids = int(frame["customer_id"].duplicated().sum())
        if duplicate_ids:
            fail("duplicates", "customer_id must be unique", duplicate_ids)

        numeric = frame[["annual_income", "debt"]].apply(pd.to_numeric, errors="coerce")
        for column in numeric:
            series = numeric[column].dropna()
            if len(series) >= 8:
                q1, q3 = series.quantile([0.25, 0.75])
                iqr = q3 - q1
                extreme = (series < q1 - 6 * iqr) | (series > q3 + 6 * iqr)
                extreme_count = int(extreme.sum())
                maximum_extremes = max(5, int(np.ceil(len(series) * 0.01)))
                if extreme_count > maximum_extremes:
                    fail(
                        "outliers",
                        f"{column} has more than 1% of values outside the 6*IQR envelope",
                        extreme_count,
                    )

        target_values = set(pd.to_numeric(frame["defaulted"], errors="coerce").dropna().astype(int))
        if not target_values.issubset({0, 1}):
            fail(
                "target_distribution",
                f"defaulted values must be binary, found {sorted(target_values)}",
            )
        positive_rate = float(pd.to_numeric(frame["defaulted"], errors="coerce").mean())
        if not allow_small and (len(frame) < 500 or positive_rate < 0.02 or positive_rate > 0.60):
            fail(
                "class_imbalance",
                f"rows={len(frame)}, positive_rate={positive_rate:.4f}; require rows>=500 and rate in [0.02, 0.60]",
            )

        report = {
            "schema_version": SCHEMA_VERSION,
            "status": "failed" if violations else "passed",
            "rows": len(frame),
            "columns": len(frame.columns),
            "positive_rate": positive_rate,
            "checks": [
                "schema",
                "missing_values",
                "range_and_type",
                "categories",
                "duplicates",
                "outliers",
                "target_distribution",
                "class_imbalance",
            ],
            "violations": violations,
            "validated_at": utc_now(),
        }
        if violations:
            raise DataValidationError(violations)
        return report


def generate_credit_data(
    rows: int, seed: int, *, drift: bool = False, degradation: bool = False
) -> pd.DataFrame:
    """Generate deterministic, documented synthetic credit-risk data."""
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(43 if not drift else 34, 12, rows), 18, 82).round().astype(int)
    income = np.clip(rng.lognormal(10.9 if not drift else 10.55, 0.48, rows), 7_000, 600_000)
    employment = rng.choice(
        sorted(ALLOWED_EMPLOYMENT),
        rows,
        p=[0.10, 0.12, 0.62, 0.16] if drift else [0.08, 0.10, 0.70, 0.12],
    )
    region = rng.choice(sorted(ALLOWED_REGIONS), rows, p=[0.26, 0.24, 0.28, 0.22])
    utilization = np.clip(
        rng.beta(2.0 if not drift else 3.5, 4.2 if not drift else 2.6, rows), 0, 1.45
    )
    debt = income * np.clip(rng.lognormal(-1.1 if not drift else -0.75, 0.65, rows), 0.01, 3.0)
    history = np.clip((age - 18) * 8 + rng.normal(0, 35, rows), 0, 720).round().astype(int)
    late = np.clip(rng.poisson(0.7 + 2.4 * utilization + (employment == "unemployed") * 1.2), 0, 12)
    score = (
        -4.2
        + 2.6 * utilization
        + 0.22 * late
        + 0.55 * (employment == "unemployed")
        + 0.25 * (employment == "contract")
        + 0.55 * (debt / np.maximum(income, 1))
        - 0.002 * history
        + 0.18 * (region == "south")
    )
    if degradation:
        score = score + rng.normal(0, 1.2, rows) + 0.8 * (region == "east")
    probability = 1.0 / (1.0 + np.exp(-np.clip(score, -30, 30)))
    target = rng.binomial(1, probability)
    return pd.DataFrame(
        {
            "customer_id": [f"C{seed}-{index:06d}" for index in range(rows)],
            "age": age,
            "annual_income": income.round(2),
            "debt": debt.round(2),
            "credit_history_months": history,
            "late_payments_12m": late,
            "utilization": utilization.round(6),
            "employment_type": employment,
            "region": region,
            "defaulted": target,
        }
    )


def persist_versioned_dataset(
    frame: pd.DataFrame, data_dir: Path, validator: DataValidator
) -> DatasetVersion:
    data_dir.mkdir(parents=True, exist_ok=True)
    report = validator.validate(frame)
    temporary = data_dir / ".dataset.tmp.csv"
    frame.to_csv(temporary, index=False, lineterminator="\n")
    digest = sha256_file(temporary)
    version = f"{SCHEMA_VERSION}-{digest[:12]}"
    target = data_dir / f"{version}.csv"
    temporary.replace(target)
    report_path = data_dir / f"{version}.validation.json"
    atomic_json(report_path, report)
    record = DatasetVersion(
        version=version,
        schema_version=SCHEMA_VERSION,
        path=str(target),
        sha256=digest,
        rows=len(frame),
        columns=len(frame.columns),
        created_at=utc_now(),
        validation_report=str(report_path),
    )
    atomic_json(data_dir / f"{version}.manifest.json", asdict(record))
    return record


def load_versioned_dataset(record: DatasetVersion, validator: DataValidator) -> pd.DataFrame:
    path = Path(record.path)
    if sha256_file(path) != record.sha256:
        raise DataValidationError([{"check": "checksum", "detail": f"dataset {path} was modified"}])
    frame = pd.read_csv(path)
    validator.validate(frame)
    return frame


def load_dataset_manifest(path: Path) -> DatasetVersion:
    with path.open(encoding="utf-8") as handle:
        return DatasetVersion(**json.load(handle))
