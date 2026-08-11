from __future__ import annotations

import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Literal

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS experiments (
  run_id TEXT PRIMARY KEY,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  status TEXT NOT NULL,
  git_commit TEXT NOT NULL,
  dataset_version TEXT NOT NULL,
  feature_version TEXT NOT NULL,
  parameters_json TEXT NOT NULL,
  metrics_json TEXT,
  environment_json TEXT NOT NULL,
  duration_seconds REAL,
  artifact_path TEXT,
  error TEXT
);
CREATE TABLE IF NOT EXISTS models (
  model_version INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL UNIQUE,
  state TEXT NOT NULL CHECK(state IN ('candidate','staging','production','archived')),
  metrics_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  training_data_version TEXT NOT NULL,
  feature_version TEXT NOT NULL,
  artifact_path TEXT NOT NULL,
  artifact_sha256 TEXT NOT NULL,
  decision TEXT NOT NULL,
  decision_reason TEXT NOT NULL,
  decided_at TEXT,
  FOREIGN KEY(run_id) REFERENCES experiments(run_id)
);
CREATE TABLE IF NOT EXISTS model_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_version INTEGER NOT NULL,
  from_state TEXT,
  to_state TEXT NOT NULL,
  decision TEXT NOT NULL,
  reason TEXT NOT NULL,
  actor TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inference_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  request_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  model_version INTEGER NOT NULL,
  latency_ms REAL NOT NULL,
  prediction INTEGER,
  confidence REAL,
  status TEXT NOT NULL,
  features_json TEXT,
  actual_label INTEGER
);
CREATE TABLE IF NOT EXISTS monitoring_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  event_type TEXT NOT NULL,
  severity TEXT NOT NULL,
  model_version INTEGER,
  payload_json TEXT NOT NULL
);
"""


class ClosingConnection(sqlite3.Connection):
    """SQLite context manager that commits or rolls back and then closes."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        try:
            super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()
        return False


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30, factory=ClosingConnection)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(SCHEMA)
    return connection
