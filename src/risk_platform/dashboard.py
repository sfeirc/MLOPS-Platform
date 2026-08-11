from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .monitoring import MonitorStore
from .registry import ModelRegistry
from .tracking import ExperimentTracker


def dashboard_data(database: Path) -> dict[str, Any]:
    registry = ModelRegistry(database)
    return {
        "production": registry.production(),
        "models": registry.list(),
        "model_events": registry.events(),
        "experiments": ExperimentTracker(database).list(),
        "monitoring": MonitorStore(database).summary(),
    }


def render_dashboard(database: Path) -> str:
    data = dashboard_data(database)
    production = data["production"] or {}
    monitoring = data["monitoring"]
    models = "".join(
        f"<tr><td>v{row['model_version']}</td><td><span class='state {row['state']}'>{row['state']}</span></td>"
        f"<td>{_number(row['metrics'].get('pr_auc'))}</td>"
        f"<td>{_number(row['metrics'].get('false_positive_rate'))}</td>"
        f"<td>{_number(row['metrics'].get('fairness', {}).get('tpr_gap'))}</td>"
        f"<td>{html.escape(row['decision'])}</td>"
        f"<td>{html.escape(row['decision_reason'])}</td></tr>"
        for row in data["models"]
    )
    experiments = "".join(
        f"<tr><td>{html.escape(row['run_id'][:8])}</td><td>{html.escape(row['status'])}</td>"
        f"<td>{html.escape(row['dataset_version'])}</td><td>{_number(row.get('duration_seconds'))}s</td></tr>"
        for row in data["experiments"]
    )
    events = (
        "".join(
            f"<li><b>{html.escape(row['severity'].upper())}</b> {html.escape(row['event_type'])} — "
            f"{html.escape(json.dumps(row['payload'].get('status', row['payload']))[:180])}</li>"
            for row in monitoring.get("events", [])
        )
        or "<li>No monitoring alerts.</li>"
    )
    distributions = monitoring.get("feature_distributions", {})
    numeric = (
        "".join(
            f"<tr><td>{html.escape(name)}</td><td>{_number(values['mean'])}</td>"
            f"<td>{_number(values['p05'])}</td><td>{_number(values['p95'])}</td></tr>"
            for name, values in distributions.get("numeric", {}).items()
        )
        or "<tr><td colspan='4'>No inference observations.</td></tr>"
    )
    categorical = "".join(
        f"<tr><td>{html.escape(name)}</td><td colspan='3'>"
        f"{html.escape(json.dumps(values, sort_keys=True))}</td></tr>"
        for name, values in distributions.get("categorical", {}).items()
    )
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>Sentinel MLOps</title>
<style>
:root{{--ink:#14213d;--accent:#ef8354;--bg:#f4f6f8;--ok:#2a9d8f;--warn:#e9c46a}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);font:15px system-ui;color:var(--ink)}}
header{{background:#14213d;color:white;padding:28px 5vw}}header p{{color:#c8d1e0}}
main{{padding:24px 5vw;max-width:1400px;margin:auto}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}
.card{{background:white;border-radius:10px;padding:18px;box-shadow:0 2px 8px #14213d12}}.value{{font-size:30px;font-weight:750}}
table{{width:100%;border-collapse:collapse}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #e8ebef}}h2{{margin-top:30px}}
.state{{padding:3px 8px;border-radius:12px;background:#dde3ea}}.production{{background:#b8eadf}}.archived{{background:#eee}}
.failed{{background:#ffd5cf}}ul{{line-height:1.7}}@media(max-width:800px){{.grid{{grid-template-columns:1fr 1fr}}}}
</style></head><body><header><h1>Sentinel MLOps control plane</h1><p>Evidence from the local registry, experiment tracker, and inference event store.</p></header>
<main><div class='grid'>
<div class='card'><small>PRODUCTION MODEL</small><div class='value'>v{production.get("model_version", "—")}</div></div>
<div class='card'><small>REQUESTS</small><div class='value'>{monitoring.get("requests") or 0}</div></div>
<div class='card'><small>P95 LATENCY</small><div class='value'>{_number(monitoring.get("p95_latency_ms"))}<small> ms</small></div></div>
<div class='card'><small>ERROR RATE</small><div class='value'>{_number(100 * (monitoring.get("error_rate") or 0))}<small>%</small></div></div>
</div><h2>Drift and monitoring events</h2><div class='card'><ul>{events}</ul></div>
<h2>Model history and decisions</h2><div class='card'><table><thead><tr><th>Model</th><th>State</th><th>PR-AUC</th><th>FPR</th><th>Region TPR gap</th><th>Decision</th><th>Reason</th></tr></thead><tbody>{models}</tbody></table></div>
<h2>Recent input feature distributions</h2><div class='card'><table><thead><tr><th>Feature</th><th>Mean / categories</th><th>P05</th><th>P95</th></tr></thead><tbody>{numeric}{categorical}</tbody></table></div>
<h2>Training experiments</h2><div class='card'><table><thead><tr><th>Run</th><th>Status</th><th>Dataset</th><th>Duration</th></tr></thead><tbody>{experiments}</tbody></table></div>
</main></body></html>"""


def _number(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f}"
