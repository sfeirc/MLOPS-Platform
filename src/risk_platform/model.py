from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .util import atomic_json, sha256_file

MODEL_FORMAT_VERSION = "numpy-logistic-v1"


@dataclass
class LogisticModel:
    weights: np.ndarray
    bias: float
    threshold: float = 0.5

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        target: np.ndarray,
        *,
        learning_rate: float = 0.08,
        epochs: int = 350,
        l2: float = 0.02,
    ) -> tuple[LogisticModel, list[float]]:
        weights = np.zeros(features.shape[1], dtype=np.float64)
        bias = 0.0
        target = target.astype(np.float64)
        positive_weight = len(target) / max(2.0 * float(target.sum()), 1.0)
        negative_weight = len(target) / max(2.0 * float((1 - target).sum()), 1.0)
        sample_weight = np.where(target == 1, positive_weight, negative_weight)
        history: list[float] = []
        for _ in range(epochs):
            logits = np.clip(features @ weights + bias, -30, 30)
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            error = (probabilities - target) * sample_weight
            weights -= learning_rate * ((features.T @ error) / len(target) + l2 * weights)
            bias -= learning_rate * float(error.mean())
            loss = -np.mean(
                sample_weight
                * (
                    target * np.log(probabilities + 1e-12)
                    + (1 - target) * np.log(1 - probabilities + 1e-12)
                )
            ) + 0.5 * l2 * float(weights @ weights)
            history.append(float(loss))
        return cls(weights, bias), history

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        logits = np.clip(features @ self.weights + self.bias, -30, 30)
        return np.asarray(1.0 / (1.0 + np.exp(-logits)), dtype=np.float64)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (self.predict_proba(features) >= self.threshold).astype(int)

    def save(self, directory: Path, metadata: dict[str, Any]) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        weights_path = directory / "weights.npz"
        np.savez_compressed(
            weights_path,
            weights=self.weights,
            bias=np.array([self.bias]),
            threshold=np.array([self.threshold]),
        )
        manifest = {
            "format": MODEL_FORMAT_VERSION,
            "weights": weights_path.name,
            "weights_sha256": sha256_file(weights_path),
            "input_features": int(len(self.weights)),
            **metadata,
        }
        atomic_json(directory / "model.json", manifest)
        return manifest

    @classmethod
    def load(cls, directory: Path) -> tuple[LogisticModel, dict[str, Any]]:
        manifest_path = directory / "model.json"
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("format") != MODEL_FORMAT_VERSION:
            raise ValueError("Unknown or missing model artifact format")
        weights_path = directory / manifest["weights"]
        if not weights_path.is_file() or sha256_file(weights_path) != manifest["weights_sha256"]:
            raise ValueError("Model artifact checksum validation failed")
        with np.load(weights_path, allow_pickle=False) as data:
            model = cls(data["weights"], float(data["bias"][0]), float(data["threshold"][0]))
        if len(model.weights) != int(manifest["input_features"]):
            raise ValueError("Model artifact feature dimension mismatch")
        return model, manifest
