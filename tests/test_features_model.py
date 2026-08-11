from __future__ import annotations

import numpy as np

from risk_platform.data import generate_credit_data
from risk_platform.features import FeaturePipeline
from risk_platform.metrics import pr_auc
from risk_platform.model import LogisticModel


def test_feature_pipeline_is_deterministic_and_shared_for_records() -> None:
    frame = generate_credit_data(1000, 11)
    pipeline = FeaturePipeline.fit(frame)
    batch = pipeline.transform(frame.iloc[:2])
    record = pipeline.transform_record(frame.iloc[0].to_dict())
    np.testing.assert_allclose(batch[0], record[0])
    np.testing.assert_array_equal(batch, pipeline.transform(frame.iloc[:2]))


def test_numpy_logistic_model_learns_signal() -> None:
    frame = generate_credit_data(3000, 12)
    pipeline = FeaturePipeline.fit(frame)
    features = pipeline.transform(frame)
    target = frame["defaulted"].to_numpy()
    model, loss = LogisticModel.fit(features, target, epochs=200)
    assert loss[-1] < loss[0]
    assert pr_auc(target, model.predict_proba(features)) > target.mean()


def test_region_is_monitoring_only_not_a_scoring_feature() -> None:
    frame = generate_credit_data(1000, 13)
    pipeline = FeaturePipeline.fit(frame)
    first = frame.iloc[[0]].copy()
    changed = first.copy()
    changed["region"] = "west" if first.iloc[0]["region"] != "west" else "east"
    np.testing.assert_array_equal(pipeline.transform(first), pipeline.transform(changed))
