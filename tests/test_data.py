from __future__ import annotations

import pytest

from risk_platform.data import DataValidationError, DataValidator, generate_credit_data


def test_generated_data_passes_full_contract() -> None:
    frame = generate_credit_data(2000, 7)
    report = DataValidator().validate(frame)
    assert report["status"] == "passed"
    assert report["positive_rate"] > 0.02


@pytest.mark.parametrize(
    ("mutation", "expected_check"),
    [
        (lambda frame: frame.drop(columns=["age"]), "schema"),
        (lambda frame: frame.assign(age=-1), "range_and_type"),
        (lambda frame: frame.assign(employment_type="pirate"), "category"),
        (lambda frame: frame.assign(customer_id="duplicate"), "duplicates"),
        (lambda frame: frame.assign(annual_income=None), "missing_values"),
    ],
)
def test_corrupt_data_fails_loudly(mutation: object, expected_check: str) -> None:
    frame = generate_credit_data(1000, 8)
    with pytest.raises(DataValidationError) as captured:
        DataValidator().validate(mutation(frame))  # type: ignore[operator]
    assert expected_check in {item["check"] for item in captured.value.violations}
