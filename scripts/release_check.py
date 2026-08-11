from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a reproducible Sentinel release candidate")
    parser.add_argument("--tag", required=True, help="Expected tag, for example v0.1.0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    version = re.search(
        r'^version = "([^"]+)"$', (root / "pyproject.toml").read_text(), re.MULTILINE
    )
    if version is None or args.tag != f"v{version.group(1)}":
        raise SystemExit(f"tag {args.tag} does not match project version")
    commands = [
        [sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"],
        [sys.executable, "-m", "pytest", "-q"],
        [sys.executable, "-m", "build"],
    ]
    for command in commands:
        subprocess.run(command, cwd=root, check=True)  # noqa: S603
    for artifact in sorted((root / "dist").iterdir()):
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        print(f"{digest}  {artifact.name}")


if __name__ == "__main__":
    main()
