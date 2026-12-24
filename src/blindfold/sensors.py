"""Sensors: cheap probes that turn the state of the world into events.

* change probes      -> source.changed / file.landed  (a source moved past its watermark)
* gold integrity     -> publish.failed (kind gold_drift) when a mart no longer reconciles
                        with the silver versions it was published from (hand edits, rogue jobs)
* freshness          -> freshness.breached / freshness.recovered against the contract
* probe failures     -> pipeline.error

Every sensor deduplicates (pending events or a state key), so a broken source
or a stale table raises one event, not one per poll.
"""

from __future__ import annotations

from typing import Any

from .catalog import ENTITIES, MARTS
from .pipeline import Pipeline


class Sensors:
    def __init__(self, pipeline: Pipeline):
        self.pipe = pipeline
        self.control = pipeline.control

    def poll(self) -> list[int]:
        emitted: list[int] = []
        emitted += self.check_gold()
        emitted += self.check_sources()
        emitted += self.check_freshness()
        return emitted

    # ------------------------------------------------------------------ change probes
    def check_sources(self) -> list[int]:
        out = []
        for name, e in ENTITIES.items():
            if self.pipe.paused(name):
                continue
            event_type = "file.landed" if e.platform == "files" else "source.changed"
            if self.control.pending_events(event_type, name):
                continue
            key = f"sensor_error:{name}"
            try:
                changed = self.pipe.has_changes(name)
            except Exception as exc:  # noqa: BLE001 - a dead source becomes an event, not a crash
                message = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
                if self.control.get_state(key) != message:
                    self.control.set_state(key, message)
                    out.append(self.control.emit("pipeline.error", name, {
                        "stage": "sensor", "error": message, "platform": e.platform, "location": e.location}))
                continue
            if self.control.get_state(key) is not None:
                self.control.delete_state(key)
            if changed:
                payload: dict[str, Any] = {"platform": e.platform, "location": e.location,
                                           "watermark": self.pipe.watermark(name)}
                hw = self.pipe.source_high_water(name)
                if e.platform == "files":
                    payload["files"] = hw
                else:
                    payload["high_water"] = hw
                out.append(self.control.emit(event_type, name, payload))
        return out

    # ------------------------------------------------------------------ gold integrity
    def check_gold(self) -> list[int]:
        out = []
        for mart in MARTS:
            if self.control.pending_events("publish.failed"):
                break
            try:
                status = self.pipe.verify_gold(mart)
            except Exception:  # noqa: BLE001 - verification is best effort; publish itself reconciles
                continue
            if status is None:
                continue
            key = f"gold_drift:{mart}"
            if status["ok"]:
                if self.control.get_state(key) is not None:
                    self.control.delete_state(key)
                continue
            if self.control.get_state(key) == status["publish_id"]:
                continue  # already reported for this publish
            self.control.set_state(key, status["publish_id"])
            out.append(self.control.emit("publish.failed", None, {
                "mart": mart, "kind": "gold_drift",
                "detail": "the Snowflake table no longer matches the silver versions of its latest publish",
                **status}))
        return out

    # ------------------------------------------------------------------ freshness
    def check_freshness(self) -> list[int]:
        out = []
        for name in ENTITIES:
            try:
                f = self.pipe.freshness(name)
            except Exception:  # noqa: BLE001
                continue
            if f is None or f["age_hours"] is None:
                continue
            key = f"freshness:{name}"
            breached_before = bool(self.control.get_state(key, False))
            if f["breached"] and not breached_before:
                self.control.set_state(key, True)
                held = self.pipe.held_batches(name)
                out.append(self.control.emit("freshness.breached", name, {
                    **f, "paused": self.pipe.paused(name), "held_or_queued_batches": len(held),
                    "oldest_held": held[0]["batch_id"] if held else None}))
            elif not f["breached"] and breached_before:
                self.control.delete_state(key)
                out.append(self.control.emit("freshness.recovered", name, f))
        return out
