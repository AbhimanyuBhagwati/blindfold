"""Web dashboard. Reads only the control plane (SQLite); approving or rejecting just records the decision,
which the orchestrator executes on its next cycle (`blindfold run --watch` keeps one running)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .catalog import ENTITIES, MARTS
from .config import Settings
from .control import ControlPlane
from .policy import ROLES
from .specs import diff_columns, diff_items

STATIC = Path(__file__).parent / "static"
ROUTINE = ("source.changed", "file.landed", "silver.updated")


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="Blindfold", docs_url=None, redoc_url=None)
    control = ControlPlane(settings.control_db)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        stats = {s["dataset"]: s for s in control.catalog_stats()}
        entities = []
        for name, e in ENTITIES.items():
            held = control.rows("SELECT batch_id, status, hold_reason FROM batches WHERE entity = ? AND status IN "
                                "('held_schema','held_quality','held_anomaly','queued') ORDER BY rowid", (name,))
            last = control.row("SELECT status, created_at FROM batches WHERE entity = ? ORDER BY rowid DESC LIMIT 1",
                               (name,))
            spec_v = {k: (control.row("SELECT MAX(version) AS v FROM specs WHERE entity = ? AND kind = ?",
                                      (name, k)) or {}).get("v") for k in ("contract", "transform")}
            entities.append({
                "name": name, "platform": e.platform, "location": e.location, "owner": e.owner,
                "source": stats.get(f"source.{name}"), "bronze": stats.get(f"bronze.{name}"),
                "silver": stats.get(f"silver.{name}"), "quarantine": stats.get(f"quarantine.{name}"),
                "held": held, "last_batch": last, "paused": bool(control.get_state(f"paused:{name}", False)),
                "stale": bool(control.get_state(f"freshness:{name}", False)), "versions": spec_v,
            })
        marts = []
        for m in MARTS.values():
            pubs = control.publishes(m.name, limit=1)
            marts.append({"name": m.name, "depends_on": list(m.depends_on), "description": m.description,
                          "stats": stats.get(f"gold.{m.name.lower()}"), "last": pubs[0] if pubs else None,
                          "drift": control.get_state(f"gold_drift:{m.name}") is not None})
        totals = control.row("SELECT COUNT(*) AS episodes, COALESCE(SUM(cost_usd), 0) AS cost, "
                             "COALESCE(SUM(tool_calls), 0) AS ops FROM episodes")
        engines = [r["engine"] for r in control.rows("SELECT DISTINCT engine FROM episodes")]
        return {
            "sim_now": control.get_state("sim.now"), "tick": control.get_state("sim.tick", 0),
            "entities": entities, "marts": marts, "totals": totals, "engines": engines,
            "events": (control.row("SELECT COUNT(*) AS n FROM events") or {}).get("n", 0),
            "pending_approvals": len(control.approvals("pending")),
            "open_incidents": len(control.incidents("open", limit=500)),
            "spec_changes": (control.row("SELECT COUNT(*) AS n FROM specs WHERE version > 1") or {}).get("n", 0),
        }

    @app.get("/api/events")
    def events(limit: int = 80, routine: bool = False) -> list[dict[str, Any]]:
        rows = control.events(limit * (1 if routine else 4))
        if not routine:
            rows = [e for e in rows if e["type"] not in ROUTINE or e["status"] == "failed"]
        return rows[:limit]

    @app.get("/api/episodes")
    def episodes(limit: int = 60) -> list[dict[str, Any]]:
        out = control.episodes(limit)
        for ep in out:
            ev = control.row("SELECT type, entity FROM events WHERE id = ?", (ep["event_id"],)) or {}
            ep["event_type"], ep["entity"] = ev.get("type"), ev.get("entity")
            ep["role_title"] = ROLES.get(ep["role"], {}).get("title", ep["role"])
        return out

    @app.get("/api/episodes/{episode_id}")
    def episode(episode_id: int) -> dict[str, Any]:
        ep = control.get_episode(episode_id)
        if ep is None:
            raise HTTPException(404, "no such episode")
        ep["event"] = control.row("SELECT * FROM events WHERE id = ?", (ep["event_id"],))
        ep["role_title"] = ROLES.get(ep["role"], {}).get("title", ep["role"])
        ep["audit"] = control.audit_log(episode_id=episode_id)
        return ep

    @app.get("/api/audit")
    def audit(limit: int = 150) -> list[dict[str, Any]]:
        return control.audit_log(limit=limit)

    @app.get("/api/approvals")
    def approvals() -> list[dict[str, Any]]:
        return control.approvals()

    @app.post("/api/approvals/{approval_id}/{decision}")
    def decide(approval_id: int, decision: str) -> dict[str, Any]:
        if decision not in ("approve", "reject"):
            raise HTTPException(400, "decision must be approve or reject")
        ok = control.decide_approval(approval_id, "approved" if decision == "approve" else "rejected",
                                     "human:dashboard")
        if not ok:
            raise HTTPException(409, "approval is not pending")
        return {"ok": True, "note": "recorded; the orchestrator applies it on its next cycle"}

    @app.get("/api/incidents")
    def incidents() -> list[dict[str, Any]]:
        return control.incidents(limit=200)

    @app.get("/api/specs")
    def spec_changes(limit: int = 80) -> list[dict[str, Any]]:
        rows = control.rows("SELECT entity, kind, version, author, reason, created_at FROM specs "
                            "ORDER BY created_at DESC, version DESC LIMIT ?", (limit,))
        return rows

    @app.get("/api/specs/{entity}/{kind}/{version}")
    def spec(entity: str, kind: str, version: int) -> dict[str, Any]:
        body = control.get_spec(entity, kind, version)
        if body is None:
            raise HTTPException(404, "no such spec version")
        prev = control.get_spec(entity, kind, version - 1) if version > 1 else None
        diff: dict[str, Any] = {}
        if prev:
            if kind == "transform":
                diff["rules"] = diff_items(prev["rules"], body["rules"])
            else:
                diff["checks"] = diff_items(prev["checks"], body["checks"])
                diff["columns"] = diff_columns(prev, body)
        meta = control.row("SELECT author, reason, created_at FROM specs WHERE entity = ? AND kind = ? AND version = ?",
                           (entity, kind, version))
        return {"entity": entity, "kind": kind, "version": version, "body": body, "diff": diff, **(meta or {})}

    return app
