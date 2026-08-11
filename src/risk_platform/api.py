from __future__ import annotations

import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .dashboard import dashboard_data, render_dashboard
from .deployment import DeploymentError, load_deployment
from .features import FeaturePipeline
from .model import LogisticModel
from .monitoring import MonitorStore
from .settings import Paths


class PredictionRequest(BaseModel):
    customer_id: str = Field(min_length=1, max_length=100)
    age: Annotated[int, Field(ge=18, le=100)]
    annual_income: Annotated[float, Field(ge=5000, le=1_000_000)]
    debt: Annotated[float, Field(ge=0, le=2_000_000)]
    credit_history_months: Annotated[int, Field(ge=0, le=900)]
    late_payments_12m: Annotated[int, Field(ge=0, le=12)]
    utilization: Annotated[float, Field(ge=0, le=1.5)]
    employment_type: Annotated[str, Field(pattern="^(contract|salaried|self_employed|unemployed)$")]
    region: Annotated[str, Field(pattern="^(east|north|south|west)$")]


class LabelRequest(BaseModel):
    request_id: str
    actual_label: Annotated[int, Field(ge=0, le=1)]


class Runtime:
    def __init__(self, paths: Paths, environment: str) -> None:
        self.paths = paths
        self.environment = environment
        self.deployment: dict[str, Any] | None = None
        self.model: LogisticModel | None = None
        self.pipeline: FeaturePipeline | None = None
        self.error: str | None = None

    def load(self) -> None:
        try:
            self.deployment = load_deployment(self.paths, self.environment)
            artifact = Path(self.deployment["artifact_path"])
            self.model, _ = LogisticModel.load(artifact)
            self.pipeline = FeaturePipeline.load(artifact / "features.json")
            self.error = None
        except (OSError, ValueError, DeploymentError) as error:
            self.error = str(error)
            self.model = None
            self.pipeline = None

    @property
    def ready(self) -> bool:
        return self.model is not None and self.pipeline is not None and self.deployment is not None


def create_app(paths: Paths, environment: str = "production") -> FastAPI:
    paths.ensure()
    runtime = Runtime(paths, environment)
    store = MonitorStore(paths.database)
    registry = CollectorRegistry()
    requests = Counter(
        "sentinel_requests_total",
        "Inference requests",
        ["status", "model_version"],
        registry=registry,
    )
    latency = Histogram("sentinel_request_latency_seconds", "Inference latency", registry=registry)
    predictions = Gauge("sentinel_prediction_rate", "Most recent prediction", registry=registry)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        runtime.load()
        yield

    app = FastAPI(title="Sentinel credit-risk inference", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/ready")
    def ready(response: Response) -> dict[str, Any]:
        if not runtime.ready:
            response.status_code = 503
        return {"status": "ready" if runtime.ready else "not_ready", "error": runtime.error}

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        if not runtime.ready:
            raise HTTPException(503, runtime.error or "model not loaded")
        return runtime.deployment or {}

    @app.post("/predict")
    def predict(payload: PredictionRequest) -> dict[str, Any]:
        if not runtime.ready or runtime.model is None or runtime.pipeline is None:
            raise HTTPException(503, runtime.error or "model not loaded")
        request_id = uuid.uuid4().hex
        version = int((runtime.deployment or {})["model_version"])
        started = time.perf_counter()
        values = payload.model_dump()
        try:
            probability = float(
                runtime.model.predict_proba(runtime.pipeline.transform_record(values))[0]
            )
            prediction = int(probability >= runtime.model.threshold)
            elapsed_ms = (time.perf_counter() - started) * 1000
            store.log_prediction(
                request_id=request_id,
                model_version=version,
                latency_ms=elapsed_ms,
                prediction=prediction,
                confidence=probability,
                status="ok",
                features=values,
            )
            requests.labels(status="ok", model_version=str(version)).inc()
            latency.observe(elapsed_ms / 1000)
            predictions.set(prediction)
            return {
                "request_id": request_id,
                "model_version": version,
                "prediction": prediction,
                "default_probability": probability,
            }
        except Exception as error:
            elapsed_ms = (time.perf_counter() - started) * 1000
            store.log_prediction(
                request_id=request_id,
                model_version=version,
                latency_ms=elapsed_ms,
                prediction=None,
                confidence=None,
                status="error",
                features=values,
            )
            requests.labels(status="error", model_version=str(version)).inc()
            raise HTTPException(500, "inference failed") from error

    @app.post("/labels")
    def label(payload: LabelRequest) -> dict[str, str]:
        try:
            store.add_label(payload.request_id, payload.actual_label)
        except ValueError as error:
            raise HTTPException(404, str(error)) from error
        return {"status": "recorded"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type="text/plain; version=0.0.4")

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        return render_dashboard(paths.database)

    @app.get("/dashboard-data")
    def dashboard_json() -> dict[str, Any]:
        return dashboard_data(paths.database)

    return app


def main() -> None:
    import uvicorn

    root = Path(os.environ.get("SENTINEL_ROOT", Path.cwd()))
    runtime = Path(os.environ.get("SENTINEL_RUNTIME", root / "runtime"))
    environment = os.environ.get("SENTINEL_ENV", "production")
    uvicorn.run(
        create_app(Paths.from_root(root, runtime), environment),
        host="0.0.0.0",  # noqa: S104  # nosec B104
        port=8000,
    )
