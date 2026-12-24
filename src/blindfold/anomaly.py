"""Batch anomaly detection against a rolling baseline of recently published batches.

Checks catch rules being broken; anomalies catch data that is *valid but
suspicious*: a batch with 5% of the usual volume, a null rate that jumped, or
a mean that moved 100x (the classic cents-vs-dollars unit change).
"""

from __future__ import annotations

import statistics
from typing import Any

import duckdb

from .config import AnomalySettings
from .util import qident


def batch_metrics(con: duckdb.DuckDBPyConnection, view: str, contract: dict[str, Any]) -> dict[str, float]:
    cols = {r[0]: r[1] for r in con.execute(f"DESCRIBE {view}").fetchall()}
    total = int(con.execute(f"SELECT COUNT(*) FROM {view}").fetchall()[0][0])
    metrics: dict[str, float] = {"row_count": float(total)}
    if total == 0:
        return metrics
    for c in contract["columns"]:
        name = c["name"]
        if name in cols and not c.get("deprecated"):
            nulls = con.execute(f"SELECT COUNT(*) FILTER (WHERE {qident(name)} IS NULL) FROM {view}").fetchall()[0][0]
            metrics[f"null_rate.{name}"] = nulls / total
    for name in (contract.get("anomaly") or {}).get("numeric_columns", []):
        if name in cols:
            mean = con.execute(f"SELECT AVG(TRY_CAST({qident(name)} AS DOUBLE)) FROM {view}").fetchall()[0][0]
            if mean is not None:
                metrics[f"mean.{name}"] = float(mean)
    return metrics


def detect(metrics: dict[str, float], history: list[dict[str, Any]], contract: dict[str, Any],
           cfg: AnomalySettings) -> list[dict[str, Any]]:
    if len(history) < cfg.min_baseline:
        return []
    findings: list[dict[str, Any]] = []
    spec = contract.get("anomaly") or {}

    def baseline(metric: str) -> float | None:
        values = [h["metrics"][metric] for h in history if metric in h["metrics"]]
        return statistics.median(values) if len(values) >= cfg.min_baseline else None

    if spec.get("volume", True):
        base = baseline("row_count")
        rows = metrics.get("row_count", 0.0)
        if base and base >= 20:
            ratio = rows / base
            if ratio < cfg.volume_low:
                findings.append({"kind": "volume_drop", "metric": "row_count", "value": rows,
                                 "baseline_median": base, "ratio": round(ratio, 3)})
            elif ratio > cfg.volume_high:
                findings.append({"kind": "volume_spike", "metric": "row_count", "value": rows,
                                 "baseline_median": base, "ratio": round(ratio, 3)})

    for metric, value in metrics.items():
        if metric.startswith("null_rate."):
            base = baseline(metric)
            if base is not None and value - base > cfg.null_jump:
                findings.append({"kind": "null_spike", "metric": metric, "value": round(value, 4),
                                 "baseline_median": round(base, 4), "delta": round(value - base, 4)})
        elif metric.startswith("mean."):
            base = baseline(metric)
            if base and value and base > 0:
                ratio = value / base
                if ratio > cfg.mean_ratio or ratio < 1 / cfg.mean_ratio:
                    findings.append({"kind": "mean_shift", "metric": metric, "value": round(value, 4),
                                     "baseline_median": round(base, 4), "ratio": round(ratio, 3)})
    return findings
