from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from .api import create_app
from .dashboard import render_dashboard
from .data import DataValidator, generate_credit_data, persist_versioned_dataset
from .deployment import DeploymentManager
from .features import FeaturePipeline
from .gates import evaluate_candidate
from .model import LogisticModel
from .monitoring import MonitorStore, build_reference_profile, detect_drift
from .orchestrator import controlled_retraining
from .registry import ModelRegistry
from .settings import Paths, load_config
from .training import train_candidate
from .util import atomic_json


def run_demo(root: Path, output: Path | None = None, port: int = 8765) -> dict[str, Any]:
    run_name = datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ")
    output = (output or root / "demo_artifacts" / run_name).resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = Paths.from_root(root, output / "runtime")
    config = load_config(root, "production")
    timeline: list[dict[str, Any]] = []

    baseline = generate_credit_data(12000, int(config["seed"]))
    dataset = persist_versioned_dataset(baseline, paths.data, DataValidator())
    champion = train_candidate(dataset, paths, config)
    bootstrap_report = evaluate_candidate(
        candidate_version=champion.model_version,
        candidate_artifact=champion.artifact_path,
        validation=champion.validation_frame,
        quality_config=config["quality_gates"],
        report_path=paths.reports / "bootstrap-evaluation.json",
    )
    if not bootstrap_report.passed:
        failed = [gate.name for gate in bootstrap_report.gates if not gate.passed]
        raise RuntimeError(f"Bootstrap model failed configured gates: {failed}")
    registry = ModelRegistry(paths.database)
    manager = DeploymentManager(paths, registry)
    manager.deploy(
        champion.model_version,
        "staging",
        actor="demo-bootstrap-controller",
        approval_reason="bootstrap candidate passed recorded gates",
    )
    manager.deploy(
        champion.model_version,
        "production",
        actor="demo-human-approver",
        approval_reason="explicit bootstrap approval for deterministic demonstration",
    )
    timeline.append({"step": "production_started", "model_version": champion.model_version})

    model, _ = LogisticModel.load(champion.artifact_path)
    features = FeaturePipeline.load(champion.artifact_path / "features.json")
    reference_probability = model.predict_proba(features.transform(champion.validation_frame))
    reference_path = paths.reports / "reference-profile.json"
    reference = build_reference_profile(
        champion.validation_frame, reference_probability, reference_path
    )

    server = uvicorn.Server(
        uvicorn.Config(create_app(paths), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _wait_ready(port)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10) as client:
            healthy = generate_credit_data(250, int(config["seed"]) + 1)
            _send_traffic(client, healthy)
            current = MonitorStore(paths.database).recent_frame(champion.model_version, 250)
            normal_drift = detect_drift(reference, current, config["drift"])
            timeline.append(
                {"step": "normal_traffic", "drift_status": normal_drift["status"], "requests": 250}
            )

            shifted = generate_credit_data(
                850, int(config["seed"]) + 2, drift=True, degradation=True
            )
            _send_traffic(client, shifted)
            observations = MonitorStore(paths.database).recent_frame(champion.model_version, 850)
            drift = detect_drift(reference, observations, config["drift"])
            timeline.append(
                {
                    "step": "population_shift",
                    "drift_status": drift["status"],
                    "signals": drift["signals"],
                }
            )

            challenger_config = json.loads(json.dumps(config))
            challenger_config["training"]["epochs"] = 2
            decision = controlled_retraining(
                incoming_frame=shifted,
                reference_profile=reference,
                current_observations=observations,
                paths=paths,
                config=challenger_config,
            )
            timeline.append({"step": "controlled_retraining", "decision": decision["status"]})
            model_info = client.get("/model-info").json()
            if model_info["model_version"] != champion.model_version:
                raise AssertionError("Rejected challenger changed the active service model")
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    dashboard = render_dashboard(paths.database)
    (output / "dashboard.html").write_text(dashboard, encoding="utf-8")
    result = {
        "run_directory": str(output),
        "production_model": champion.model_version,
        "decision": timeline[-1]["decision"],
        "timeline": timeline,
        "dashboard": str(output / "dashboard.html"),
        "retraining_report": str(paths.reports / "latest-retraining.json"),
    }
    atomic_json(output / "summary.json", result)
    latest = root / "demo_artifacts" / "latest.json"
    atomic_json(latest, result)
    atomic_json(
        root / "reports" / "latest-demo.json",
        {
            "generated_at": datetime.now(UTC).isoformat(),
            "production_model": champion.model_version,
            "decision": timeline[-1]["decision"],
            "timeline": timeline,
            "note": "Generated by the deterministic demo; detailed artifacts remain in the run directory.",
        },
    )
    evaluation_path = Path(decision["evaluation_report"])
    with evaluation_path.open(encoding="utf-8") as handle:
        atomic_json(root / "reports" / "latest-demo-evaluation.json", json.load(handle))
    return result


def _send_traffic(client: httpx.Client, frame: Any) -> None:
    for record in frame.drop(columns=["defaulted"]).to_dict(orient="records"):
        response = client.post("/predict", json=record)
        response.raise_for_status()


def _wait_ready(port: int) -> None:
    for _ in range(100):
        try:
            url = f"http://127.0.0.1:{port}/ready"
            with urllib.request.urlopen(url, timeout=0.5) as response:  # nosec B310 - fixed loopback URL
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("Demo API did not become ready")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete Sentinel drift-to-decision demonstration"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    result = run_demo(args.root.resolve(), args.output, args.port)
    print("\nSENTINEL DEMO COMPLETE")
    for item in result["timeline"]:
        print(f"  {item['step']}: {json.dumps(item, sort_keys=True)}")
    print(f"  dashboard: {result['dashboard']}")
