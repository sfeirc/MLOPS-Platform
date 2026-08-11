from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .database import connect
from .util import canonical_json, utc_now


@dataclass(frozen=True)
class Run:
    run_id: str


class ExperimentTracker:
    def __init__(self, database: Path) -> None:
        self.database = database

    def start(
        self,
        *,
        git_commit: str,
        dataset_version: str,
        feature_version: str,
        parameters: dict[str, Any],
        environment: dict[str, Any],
    ) -> Run:
        run = Run(uuid.uuid4().hex)
        with connect(self.database) as connection:
            connection.execute(
                "INSERT INTO experiments VALUES (?, ?, NULL, 'running', ?, ?, ?, ?, NULL, ?, NULL, NULL, NULL)",
                (
                    run.run_id,
                    utc_now(),
                    git_commit,
                    dataset_version,
                    feature_version,
                    canonical_json(parameters),
                    canonical_json(environment),
                ),
            )
        return run

    def complete(
        self, run: Run, metrics: dict[str, Any], duration: float, artifact_path: Path
    ) -> None:
        with connect(self.database) as connection:
            connection.execute(
                "UPDATE experiments SET finished_at=?, status='completed', metrics_json=?, duration_seconds=?, artifact_path=? WHERE run_id=?",
                (utc_now(), canonical_json(metrics), duration, str(artifact_path), run.run_id),
            )

    def fail(self, run: Run, error: Exception, duration: float) -> None:
        with connect(self.database) as connection:
            connection.execute(
                "UPDATE experiments SET finished_at=?, status='failed', duration_seconds=?, error=? WHERE run_id=?",
                (utc_now(), duration, repr(error), run.run_id),
            )

    def list(self) -> list[dict[str, Any]]:
        with connect(self.database) as connection:
            rows = connection.execute(
                "SELECT * FROM experiments ORDER BY started_at DESC"
            ).fetchall()
        return [
            _decode(dict(row), ("parameters_json", "metrics_json", "environment_json"))
            for row in rows
        ]


def _decode(value: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    for field in fields:
        raw = value.pop(field, None)
        value[field.removesuffix("_json")] = json.loads(raw) if raw else None
    return value
