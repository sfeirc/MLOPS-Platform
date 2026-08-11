from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import DatasetVersion, DataValidator, load_versioned_dataset
from .features import FEATURE_PIPELINE_VERSION, FeaturePipeline
from .metrics import binary_metrics
from .model import LogisticModel
from .registry import ModelRegistry
from .settings import Paths
from .tracking import ExperimentTracker
from .util import environment_info, git_commit


@dataclass(frozen=True)
class TrainingResult:
    run_id: str
    model_version: int
    artifact_path: Path
    metrics: dict[str, Any]
    validation_frame: pd.DataFrame


def train_candidate(
    dataset: DatasetVersion,
    paths: Paths,
    config: dict[str, Any],
    *,
    seed_offset: int = 0,
) -> TrainingResult:
    paths.ensure()
    frame = load_versioned_dataset(dataset, DataValidator())
    training, validation = _stratified_split(frame, seed=int(config["seed"]) + seed_offset)
    pipeline = FeaturePipeline.fit(training)
    tracker = ExperimentTracker(paths.database)
    parameters = dict(config["training"])
    run = tracker.start(
        git_commit=git_commit(paths.root),
        dataset_version=dataset.version,
        feature_version=FEATURE_PIPELINE_VERSION,
        parameters=parameters,
        environment=environment_info(),
    )
    started = time.perf_counter()
    artifact_path = paths.artifacts / run.run_id
    try:
        model, loss = LogisticModel.fit(
            pipeline.transform(training),
            training["defaulted"].to_numpy(),
            learning_rate=float(parameters["learning_rate"]),
            epochs=int(parameters["epochs"]),
            l2=float(parameters["l2"]),
        )
        training_probability = model.predict_proba(pipeline.transform(training))
        negative_probability = training_probability[training["defaulted"].to_numpy() == 0]
        model.threshold = float(np.quantile(negative_probability, 0.78))
        probabilities = model.predict_proba(pipeline.transform(validation))
        metrics = binary_metrics(
            validation["defaulted"].to_numpy(),
            probabilities,
            validation["region"].astype(str).to_numpy(),
            threshold=model.threshold,
        )
        metrics["training_loss_initial"] = loss[0]
        metrics["training_loss_final"] = loss[-1]
        artifact_path.mkdir(parents=True, exist_ok=True)
        pipeline.save(artifact_path / "features.json", dataset_version=dataset.version)
        model.save(
            artifact_path,
            {
                "run_id": run.run_id,
                "dataset_version": dataset.version,
                "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
                "metrics": metrics,
            },
        )
        duration = time.perf_counter() - started
        tracker.complete(run, metrics, duration, artifact_path)
        version = ModelRegistry(paths.database).register(
            run_id=run.run_id,
            metrics=metrics,
            dataset_version=dataset.version,
            feature_version=FEATURE_PIPELINE_VERSION,
            artifact_path=artifact_path,
        )
        return TrainingResult(run.run_id, version, artifact_path, metrics, validation)
    except Exception as error:
        tracker.fail(run, error, time.perf_counter() - started)
        raise


def _stratified_split(
    frame: pd.DataFrame, *, seed: int, validation_fraction: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for _, group in frame.groupby("defaulted"):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        cut = max(1, int(len(indices) * validation_fraction))
        validation_indices.extend(indices[:cut].tolist())
        train_indices.extend(indices[cut:].tolist())
    return (
        frame.loc[sorted(train_indices)].reset_index(drop=True),
        frame.loc[sorted(validation_indices)].reset_index(drop=True),
    )
