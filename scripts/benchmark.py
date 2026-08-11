from __future__ import annotations

import csv
import json
import platform
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import matplotlib.pyplot as plt
import numpy as np
import uvicorn

from risk_platform.api import create_app
from risk_platform.data import DataValidator, generate_credit_data, persist_versioned_dataset
from risk_platform.deployment import DeploymentManager
from risk_platform.registry import ModelRegistry
from risk_platform.settings import Paths, load_config
from risk_platform.training import train_candidate
from risk_platform.util import atomic_json, environment_info, git_commit, utc_now

CONCURRENCY_LEVELS = [1, 4, 16]
REQUESTS_PER_LEVEL = 240
PORT = 8766


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = root / "benchmarks" / "results" / stamp
    output.mkdir(parents=True, exist_ok=False)
    config = load_config(root, "production")
    with TemporaryDirectory(prefix="sentinel-benchmark-") as temporary:
        paths = Paths.from_root(root, Path(temporary))
        training_data = generate_credit_data(12000, int(config["seed"]))
        dataset = persist_versioned_dataset(training_data, paths.data, DataValidator())
        candidate = train_candidate(dataset, paths, config)
        registry = ModelRegistry(paths.database)
        manager = DeploymentManager(paths, registry)
        manager.deploy(
            candidate.model_version, "staging", actor="benchmark", approval_reason="fixture"
        )
        manager.deploy(
            candidate.model_version, "production", actor="benchmark", approval_reason="fixture"
        )
        server = uvicorn.Server(
            uvicorn.Config(create_app(paths), host="127.0.0.1", port=PORT, log_level="warning")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        _wait_ready()
        try:
            raw, summary = _measure()
        finally:
            server.should_exit = True
            thread.join(timeout=10)

    _write_csv(output / "raw_measurements.csv", raw)
    atomic_json(output / "summary.json", summary)
    atomic_json(
        output / "metadata.json",
        {
            "created_at": utc_now(),
            "git_commit": git_commit(root),
            "hardware": {
                "machine": platform.machine(),
                "processor": platform.processor(),
                "logical_cpu_count": __import__("os").cpu_count(),
            },
            "operating_system": platform.platform(),
            "software": environment_info(),
            "configuration": {
                "transport": "HTTP over 127.0.0.1 to one Uvicorn process",
                "endpoint": "/predict",
                "concurrency_levels": CONCURRENCY_LEVELS,
                "requests_per_level": REQUESTS_PER_LEVEL,
                "warmup_requests": 20,
                "training_rows": 12000,
                "dataset_version": dataset.version,
                "model_version": candidate.model_version,
                "uvicorn_workers": 1,
            },
            "caveats": [
                "Loopback benchmark; it does not include a network hop, TLS, or an external gateway.",
                "SQLite monitoring writes are enabled and included in end-to-end latency.",
                "One host run is evidence for this configuration only, not a capacity claim.",
            ],
        },
    )
    _plot(output / "latency-throughput.png", summary)
    print(f"benchmark complete: {output}")
    print(json.dumps(summary, indent=2))


def _measure() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    traffic = generate_credit_data(REQUESTS_PER_LEVEL + 20, 20260819).drop(columns=["defaulted"])
    records = traffic.to_dict(orient="records")
    limits = httpx.Limits(max_connections=max(CONCURRENCY_LEVELS) + 4)
    raw: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    with httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=10, limits=limits) as client:
        for record in records[:20]:
            client.post("/predict", json=record).raise_for_status()
        for concurrency in CONCURRENCY_LEVELS:
            tasks = records[20 : 20 + REQUESTS_PER_LEVEL]
            started = time.perf_counter()

            def request(
                index_record: tuple[int, dict[str, Any]], active_concurrency: int = concurrency
            ) -> dict[str, Any]:
                index, record = index_record
                request_started = time.perf_counter_ns()
                response = client.post("/predict", json=record)
                elapsed_ms = (time.perf_counter_ns() - request_started) / 1_000_000
                return {
                    "concurrency": active_concurrency,
                    "request_index": index,
                    "latency_ms": elapsed_ms,
                    "status_code": response.status_code,
                }

            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                measurements = list(executor.map(request, enumerate(tasks)))
            elapsed = time.perf_counter() - started
            raw.extend(measurements)
            latencies = np.array([item["latency_ms"] for item in measurements])
            summary.append(
                {
                    "concurrency": concurrency,
                    "requests": len(measurements),
                    "errors": sum(item["status_code"] != 200 for item in measurements),
                    "wall_seconds": elapsed,
                    "throughput_requests_per_second": len(measurements) / elapsed,
                    "latency_ms_p50": float(np.percentile(latencies, 50)),
                    "latency_ms_p95": float(np.percentile(latencies, 95)),
                    "latency_ms_p99": float(np.percentile(latencies, 99)),
                }
            )
    return raw, summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(path: Path, summary: list[dict[str, Any]]) -> None:
    concurrency = [item["concurrency"] for item in summary]
    p95 = [item["latency_ms_p95"] for item in summary]
    throughput = [item["throughput_requests_per_second"] for item in summary]
    figure, left = plt.subplots(figsize=(8, 4.5))
    right = left.twinx()
    left.plot(concurrency, p95, marker="o", color="#ef8354", label="p95 latency")
    right.plot(concurrency, throughput, marker="s", color="#2a9d8f", label="throughput")
    left.set_xlabel("Concurrent clients")
    left.set_ylabel("p95 latency (ms)", color="#ef8354")
    right.set_ylabel("Requests / second", color="#2a9d8f")
    left.set_xticks(concurrency)
    left.grid(alpha=0.25)
    figure.suptitle("Sentinel loopback API benchmark")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _wait_ready() -> None:
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/ready", timeout=0.5) as response:  # noqa: S310
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("Benchmark API did not become ready")


if __name__ == "__main__":
    main()
