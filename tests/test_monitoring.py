from __future__ import annotations

import numpy as np
import pandas as pd

from risk_platform.data import generate_credit_data
from risk_platform.monitoring import (
    build_reference_profile,
    detect_concept_drift,
    detect_drift,
    ks_statistic,
    population_stability_index,
)


def test_psi_and_ks_are_zero_for_identical_samples(tmp_path: object) -> None:
    values = np.arange(100, dtype=float)
    proportions = np.array([0.2, 0.3, 0.5])
    assert population_stability_index(proportions, proportions) == 0.0
    assert ks_statistic(values, values) == 0.0


def test_shifted_population_triggers_drift(tmp_path: object) -> None:
    from pathlib import Path

    baseline = generate_credit_data(2000, 21)
    shifted = generate_credit_data(1000, 22, drift=True)
    reference = build_reference_profile(
        baseline, np.full(len(baseline), 0.2), Path(tmp_path) / "profile.json"
    )
    shifted["confidence"] = 0.7
    result = detect_drift(
        reference, shifted, {"psi_warning": 0.1, "psi_critical": 0.2, "ks_threshold": 0.12}
    )
    assert result["status"] == "critical"
    assert any(signal["feature"] == "utilization" for signal in result["signals"])


def test_concept_drift_waits_for_labels_then_alerts() -> None:
    unlabelled = pd.DataFrame({"actual_label": [None] * 20, "confidence": [0.5] * 20})
    assert detect_concept_drift(unlabelled, 0.8)["status"] == "insufficient_labels"
    labelled = pd.DataFrame({"actual_label": [0, 1] * 60, "confidence": [0.9, 0.1] * 60})
    assert detect_concept_drift(labelled, 0.8)["status"] == "alert"
