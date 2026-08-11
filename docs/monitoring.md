# Monitoring guide

## Signals

- API: request count, error count/rate, end-to-end latency, model version.
- Output: predicted class rate and confidence distribution.
- Input: numeric summaries and category proportions for every monitored feature.
- Data drift: PSI on fixed baseline bins plus two-sample empirical KS for numeric values.
- Concept drift: PR-AUC degradation after at least 100 labels are joined by request ID.
- Lifecycle: drift evaluations, retraining events, gate results, and promotion/rejection decisions.

## Statistics

PSI is `Σ(current-reference) × ln(current/reference)` with `1e-6` smoothing. Baseline quantiles
define fixed bins; current data never redefines them. PSI is directionless and depends on binning.

KS is the maximum absolute difference between baseline and current empirical CDFs. The platform
uses a configured effect-size threshold, not a p-value; large samples can make trivial shifts
statistically significant, while small samples have low power.

Current defaults are PSI warning `0.10`, critical `0.20`, and KS `0.12`. They are demo settings.
Crossing them creates an event and may create a candidate; it never authorizes production.

## Triage

1. Confirm sample size, window, model version, and telemetry completeness.
2. Identify shifted features and compare PSI with KS; inspect fixed-bin proportions.
3. Check prediction/confidence movement and delayed-label coverage.
4. Determine whether the shift is expected business change, pipeline breakage, or abuse.
5. Trigger controlled retraining only with a validated incoming dataset.
6. Review the champion/challenger report; do not waive failed gates without a documented policy change.

