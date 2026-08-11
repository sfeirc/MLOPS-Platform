# Data card: synthetic credit risk v1

## Intended use

Deterministic demonstration and testing of platform lifecycle behavior. It must not be used to make
real credit decisions, infer real-world default risk, or assess any population.

## Generation

`generate_credit_data(rows, seed)` samples age, income, debt, credit history, late payments,
utilization, employment type, and region. A documented logistic expression generates a default
probability, followed by a seeded Bernoulli draw. Drift mode changes age, income, utilization,
employment mix, and debt. Degradation mode adds noise and a synthetic regional term.

## Contract

The validator checks exact columns; nulls; numeric types/ranges; fixed category vocabularies;
customer-ID uniqueness; extreme 6×IQR prevalence; binary target; minimum rows; and positive-rate
bounds. Persisted versions use the CSV SHA-256 in the version and verify it again on load.

## Sensitive/protected attributes

No legally validated protected attribute is present. Region is treated as a potentially sensitive
monitoring slice and excluded from model features. That choice does not eliminate proxy effects.

## Limitations

The generator encodes assumptions rather than observed reality. It contains no temporal dynamics,
selection effects, missingness mechanisms, reporting errors, intervention effects, or realistic
label delay. Validation thresholds demonstrate controls; they are not regulatory policy.

