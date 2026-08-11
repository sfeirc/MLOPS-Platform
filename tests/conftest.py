from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from risk_platform.settings import Paths


@pytest.fixture
def root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def paths(root: Path, tmp_path: Path) -> Paths:
    return Paths.from_root(root, tmp_path / "runtime")


@pytest.fixture
def config(root: Path) -> dict[str, Any]:
    from risk_platform.settings import load_config

    return load_config(root, "production")
