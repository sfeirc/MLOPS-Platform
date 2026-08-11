from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast


@dataclass(frozen=True)
class Paths:
    root: Path
    runtime: Path

    @classmethod
    def from_root(cls, root: Path, runtime: Path | None = None) -> Paths:
        resolved = root.resolve()
        return cls(resolved, (runtime or resolved / "runtime").resolve())

    @property
    def data(self) -> Path:
        return self.runtime / "data"

    @property
    def artifacts(self) -> Path:
        return self.runtime / "artifacts"

    @property
    def reports(self) -> Path:
        return self.runtime / "reports"

    @property
    def deployments(self) -> Path:
        return self.runtime / "deployments"

    @property
    def database(self) -> Path:
        return self.runtime / "platform.db"

    def ensure(self) -> None:
        for path in (self.runtime, self.data, self.artifacts, self.reports, self.deployments):
            path.mkdir(parents=True, exist_ok=True)


def load_config(root: Path, environment: str = "production") -> dict[str, Any]:
    path = root / "configs" / f"{environment}.json"
    with path.open(encoding="utf-8") as handle:
        return cast(dict[str, Any], json.load(handle))
