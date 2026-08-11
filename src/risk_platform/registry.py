from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

from .database import connect
from .util import canonical_json, sha256_file, utc_now

VALID_TRANSITIONS = {
    "candidate": {"staging", "archived"},
    "staging": {"production", "archived"},
    "production": {"archived"},
    "archived": {"staging"},
}


class RegistryError(RuntimeError):
    pass


class ModelRegistry:
    def __init__(self, database: Path) -> None:
        self.database = database

    def register(
        self,
        *,
        run_id: str,
        metrics: dict[str, Any],
        dataset_version: str,
        feature_version: str,
        artifact_path: Path,
    ) -> int:
        manifest = artifact_path / "model.json"
        with connect(self.database) as connection:
            cursor = connection.execute(
                """INSERT INTO models
                (run_id,state,metrics_json,created_at,training_data_version,feature_version,artifact_path,
                 artifact_sha256,decision,decision_reason)
                VALUES (?, 'candidate', ?, ?, ?, ?, ?, ?, 'pending', 'awaiting quality gates')""",
                (
                    run_id,
                    canonical_json(metrics),
                    utc_now(),
                    dataset_version,
                    feature_version,
                    str(artifact_path),
                    sha256_file(manifest),
                ),
            )
            if cursor.lastrowid is None:
                raise RegistryError("Registry did not assign a model version")
            version = int(cursor.lastrowid)
            connection.execute(
                "INSERT INTO model_events(model_version,from_state,to_state,decision,reason,actor,created_at) VALUES (?,NULL,'candidate','registered','training completed','trainer',?)",
                (version, utc_now()),
            )
        return version

    def transition(
        self, version: int, to_state: str, *, decision: str, reason: str, actor: str
    ) -> None:
        with connect(self.database) as connection:
            row = connection.execute(
                "SELECT state FROM models WHERE model_version=?", (version,)
            ).fetchone()
            if row is None:
                raise RegistryError(f"Unknown model version {version}")
            current = str(row["state"])
            if to_state not in VALID_TRANSITIONS[current]:
                raise RegistryError(f"Invalid model transition {current} -> {to_state}")
            if to_state == "production":
                active = connection.execute(
                    "SELECT model_version FROM models WHERE state='production'"
                ).fetchall()
                for old in active:
                    old_version = int(old["model_version"])
                    connection.execute(
                        "UPDATE models SET state='archived', decision='superseded', decision_reason=?, decided_at=? WHERE model_version=?",
                        (f"superseded by version {version}", utc_now(), old_version),
                    )
                    connection.execute(
                        "INSERT INTO model_events(model_version,from_state,to_state,decision,reason,actor,created_at) VALUES (?,'production','archived','superseded',?,?,?)",
                        (old_version, f"superseded by version {version}", actor, utc_now()),
                    )
            connection.execute(
                "UPDATE models SET state=?, decision=?, decision_reason=?, decided_at=? WHERE model_version=?",
                (to_state, decision, reason, utc_now(), version),
            )
            connection.execute(
                "INSERT INTO model_events(model_version,from_state,to_state,decision,reason,actor,created_at) VALUES (?,?,?,?,?,?,?)",
                (version, current, to_state, decision, reason, actor, utc_now()),
            )

    def production(self) -> dict[str, Any] | None:
        with connect(self.database) as connection:
            row = connection.execute("SELECT * FROM models WHERE state='production'").fetchone()
        return _model(dict(row)) if row else None

    def get(self, version: int) -> dict[str, Any]:
        with connect(self.database) as connection:
            row = connection.execute(
                "SELECT * FROM models WHERE model_version=?", (version,)
            ).fetchone()
        if not row:
            raise RegistryError(f"Unknown model version {version}")
        return _model(dict(row))

    def list(self) -> builtins.list[dict[str, Any]]:
        with connect(self.database) as connection:
            rows = connection.execute("SELECT * FROM models ORDER BY model_version DESC").fetchall()
        return [_model(dict(row)) for row in rows]

    def events(self) -> builtins.list[dict[str, Any]]:
        with connect(self.database) as connection:
            rows = connection.execute("SELECT * FROM model_events ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]

    def rollback_target(self) -> dict[str, Any]:
        with connect(self.database) as connection:
            row = connection.execute(
                "SELECT * FROM models WHERE state='archived' ORDER BY decided_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            raise RegistryError("No archived model is available for rollback")
        return _model(dict(row))


def _model(value: dict[str, Any]) -> dict[str, Any]:
    value["metrics"] = json.loads(value.pop("metrics_json"))
    return value
