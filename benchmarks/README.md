# Benchmark protocol

`python scripts/benchmark.py` trains and deploys a fresh deterministic fixture, starts one
Uvicorn process, warms the endpoint, and sends 240 requests at client concurrency 1, 4, and
16. Monitoring writes remain enabled. Every run creates an immutable timestamped directory
containing:

- `metadata.json`: hardware, OS, package versions, commit, dataset/model versions, and config;
- `raw_measurements.csv`: per-request latency and HTTP status;
- `summary.json`: measured percentiles and throughput;
- `latency-throughput.png`: generated from the summary.

This is a loopback microbenchmark. It is useful for regression detection on comparable hosts,
not for extrapolating production capacity.
