# Model card: NumPy logistic credit-risk classifier

## Model

Binary L2-regularized logistic regression implemented with deterministic full-batch gradient descent.
The decision threshold is selected from the training negative-score distribution to target a 22%
training false-positive rate; the held-out FPR remains independently gated.

## Inputs and output

Standardized numeric inputs, two derived ratios, and fixed employment one-hot features produce a
default probability and binary decision. Region is not scored. The API returns probability,
decision, request ID, and model version.

## Evaluation

Held-out PR-AUC, accuracy, precision, recall, FPR, confusion matrix, and region-sliced TPR gap are
recorded. Candidate and champion are scored on identical candidate holdout rows. Gates also cover
sample size, artifact size, and local model-scoring p95 latency.

## Ethical and operational cautions

The model is trained only on synthetic data and is unsuitable for real decisions. Region TPR gap is
a diagnostic screen, not proof of fairness. Thresholds encode synthetic demo policy and need legal,
risk, product, and statistical review for any real use. Probabilities are not calibrated.

