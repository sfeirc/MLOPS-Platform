from __future__ import annotations

import argparse
from pathlib import Path

from .data import DataValidator, generate_credit_data, persist_versioned_dataset
from .settings import Paths, load_config
from .training import train_candidate


def train() -> None:
    parser = argparse.ArgumentParser(description="Train a versioned Sentinel candidate")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--rows", type=int, default=4000)
    parser.add_argument("--environment", choices=("staging", "production"), default="production")
    args = parser.parse_args()
    paths = Paths.from_root(args.root)
    config = load_config(paths.root, args.environment)
    dataset = persist_versioned_dataset(
        generate_credit_data(args.rows, int(config["seed"])), paths.data, DataValidator()
    )
    result = train_candidate(dataset, paths, config)
    print(
        f"candidate model v{result.model_version}; run={result.run_id}; pr_auc={result.metrics['pr_auc']:.6f}"
    )
