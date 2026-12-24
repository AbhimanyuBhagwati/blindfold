"""The orchestrator: sensors -> events -> playbooks or agent episodes.

    poll sensors ──> events (FIFO, in SQLite) ──> route
                                                  ├─ playbook:ingest     extract + process (deterministic)
                                                  ├─ playbook:publish    debounced gold publish (deterministic)
                                                  ├─ playbook:recovered  close freshness incidents
                                                  └─ agent:<role>        one agent episode (local model via
                                                                         Ollama, Claude, or the heuristic engine)
    approved approvals ──> executed through the same registry, then held batches are re-run

Nothing here looks at data: it moves events, starts episodes and makes sure
every exception ends as an event or an incident a human can see.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

from .agents.base import EpisodeOutcome, claude_credentials
from .agents.heuristic import HeuristicAgent
from .catalog import entity as get_entity
from .contracts import get_contract, get_transform
from .ops import Budget, OpContext, build_registry
from .pipeline import HELD, Pipeline
from .platforms import Platforms
from .policy import Policy
from .sensors import Sensors
from .util import loads, now_iso

log = logging.getLogger("blindfold.orchestrator")

FINISHED = ("resolved", "escalated", "no_action")


class Orchestrator:
    def __init__(self, platforms: Platforms, agent_mode: str | None = None, client: Any = None):
        self.p = platforms
        self.control = platforms.control
        self.settings = platforms.settings
        self.pipe = Pipeline(platforms)
        self.sensors = Sensors(self.pipe)
        self.policy = Policy(self.settings.policy)
        self.registry = build_registry(self.policy)
        self._client = client
        self.mode, self.mode_reason = self._resolve_mode(agent_mode or self.settings.agent.mode)
        self._claude = None
        self._ollama = None
        self._heuristic = HeuristicAgent(self.registry)

    # ------------------------------------------------------------------ agents
    def _resolve_mode(self, mode: str) -> tuple[str, str]:
        """heuristic | ollama | claude, or auto: a local Ollama model if one is ready, else the heuristic engine.

        auto never picks a paid API: Claude runs only when asked for by name."""
        if mode == "heuristic":
            return "heuristic", "configured"
        if mode == "claude":
            if self._client is not None:
                return "claude", "injected client"
            available, how = claude_credentials()
            if not available:
                raise RuntimeError("agent mode 'claude' needs Anthropic credentials: run `ant auth login` or set "
                                   f"ANTHROPIC_API_KEY ({how})")
            return "claude", how
        if mode not in ("ollama", "auto"):
            raise ValueError(f"agent mode must be auto, ollama, claude or heuristic (got {mode!r})")
        if self._client is not None:
            return "ollama", "injected client"
        from .agents.ollama import ollama_status

        ready, how = ollama_status(self.settings.ollama)
        if ready:
            return "ollama", how
        if mode == "ollama":
            raise RuntimeError(f"agent mode 'ollama' needs a running Ollama with a tool-calling model: {how}")
        return "heuristic", f"auto: {how}"

    def agent(self):
        if self.mode == "claude":
            if self._claude is None:
                from .agents.claude import ClaudeAgent

                self._claude = ClaudeAgent(self.registry, self.settings.agent, client=self._client)
            return self._claude
        if self.mode == "ollama":
            if self._ollama is None:
                from .agents.ollama import OllamaAgent

                self._ollama = OllamaAgent(self.registry, self.settings.agent, self.settings.ollama,
                                           client=self._client)
            return self._ollama
        return self._heuristic

    # ------------------------------------------------------------------ main loop
    def run_until_idle(self, max_events: int = 500, poll: bool = True, rounds: int = 3) -> Counter:
        """Poll sensors, execute approved requests, drain the event queue; repeat while that produced work."""
        stats: Counter = Counter()
        for _ in range(rounds):
            if poll:
                stats["sensor_events"] += len(self.sensors.poll())
            stats["approvals_executed"] += self.process_approvals()
            handled = 0
            while handled < max_events:
                event = self.control.next_event()
                if event is None:
                    break
                stats[self.handle(event)] += 1
                handled += 1
            stats["events"] += handled
            if handled == 0:
                break
        self.pipe.refresh_catalog_stats()
        return stats

    def watch(self, interval: float = 5.0, on_cycle=None) -> None:  # pragma: no cover - interactive
        while True:
            stats = self.run_until_idle()
            if on_cycle:
                on_cycle(stats)
            time.sleep(interval)

    def handle(self, event: dict[str, Any]) -> str:
        route = self.settings.routes.get(event["type"])
        if route is None:
            self.control.finish_event(event["id"], "logged", handler="none", note="informational event")
            return "logged"
        if route.startswith("agent:"):
            dup = self._already_reported(event, route)
            if dup:
                self.control.finish_event(event["id"], "coalesced", handler=route, note=dup)
                return "coalesced"
        try:
            if route.startswith("playbook:"):
                note = getattr(self, f"_playbook_{route.split(':', 1)[1]}")(event)
                self.control.finish_event(event["id"], "done", handler=route, note=note)
                return route
            if route.startswith("agent:"):
                return self._episode(event, route.split(":", 1)[1])
            raise ValueError(f"unknown route {route!r} for {event['type']}")
        except Exception as exc:  # noqa: BLE001 - every failure becomes visible, nothing crashes the loop
            log.exception("handling event %s failed", event["id"])
            message = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"[:800]
            self.control.finish_event(event["id"], "failed", handler=route, note=message)
            if event["type"] != "pipeline.error":
                self.control.emit("pipeline.error", event.get("entity"), {
                    "stage": route, "failed_event": event["id"], "failed_event_type": event["type"],
                    "error": message}, parent_id=event["id"])
            return "failed"

    def _already_reported(self, event: dict[str, Any], route: str) -> str | None:
        """A hold raised by an agent's own retry of the same batch was already returned to that agent."""
        if not event.get("parent_id"):
            return None
        parent = self.control.row("SELECT * FROM events WHERE id = ?", (event["parent_id"],))
        if not parent or not parent["episode_id"]:
            return None
        same_batch = loads(parent["payload"], {}).get("batch_id") == event["payload"].get("batch_id")
        if same_batch and self.settings.routes.get(parent["type"]) == route:
            return f"result was returned directly to episode #{parent['episode_id']}"
        return None

    # ------------------------------------------------------------------ playbooks
    def _playbook_ingest(self, event: dict[str, Any]) -> str:
        entity = event["entity"]
        batches = self.pipe.extract(entity)
        if not batches:
            return "no new data"
        results = [self.pipe.process_batch(b, actor="playbook:ingest", parent_event=event["id"]) for b in batches]
        return "; ".join(f"{r['batch_id']} {r['status']}" for r in results)

    def _playbook_publish(self, event: dict[str, Any]) -> str:
        others = [e for e in self.control.pending_events("silver.updated") if e["id"] != event["id"]]
        entities = {event["entity"]} | {e["entity"] for e in others}
        for e in others:
            self.control.finish_event(e["id"], "coalesced", handler="playbook:publish",
                                      note=f"published together with event #{event['id']}")
        marts = self.pipe.affected_marts(entities)
        if not marts:
            return "no marts depend on " + ", ".join(sorted(entities))
        results = self.pipe.publish_marts(marts, actor="playbook:publish",
                                          reason="silver updated: " + ", ".join(sorted(entities)))
        return "; ".join(f"{r['mart']} {r['status']}" for r in results)

    def _playbook_recovered(self, event: dict[str, Any]) -> str:
        closed = 0
        for inc in self.control.incidents("open", limit=200):
            if inc["entity"] == event["entity"] and inc.get("kind") == "freshness":
                p = event["payload"]
                self.control.resolve_incident(inc["id"], f"freshness recovered: newest row {p.get('newest')} "
                                                         f"({p.get('age_hours')}h old)")
                closed += 1
        return f"closed {closed} freshness incident(s)"

    # ------------------------------------------------------------------ agent episodes
    def _episode(self, event: dict[str, Any], role: str) -> str:
        agent = self.agent()
        episode_id = self.control.start_episode(event["id"], role, agent.engine, agent.model)
        ctx = OpContext(pipeline=self.pipe, actor=f"agent:{role}#{episode_id}", role=role, episode_id=episode_id,
                        event=event, budget=Budget(max_tool_calls=self.settings.agent.max_tool_calls))
        try:
            outcome = agent.run(ctx, event, self._context(event, role))
        except Exception as exc:  # noqa: BLE001 - e.g. API errors: the episode fails, a human gets an incident
            log.exception("episode %s failed", episode_id)
            outcome = EpisodeOutcome("error", f"{type(exc).__name__}: {str(exc)[:500]}",
                                     [{"type": "end", "status": "error", "text": str(exc)[:2000]}])
        u = outcome.usage or {}
        self.control.update_episode(
            episode_id, status=outcome.status, ended_at=now_iso(), summary=outcome.summary[:4000],
            turns=int(u.get("turns", 0)), tool_calls=ctx.calls, input_tokens=int(u.get("input_tokens", 0)),
            output_tokens=int(u.get("output_tokens", 0)), cache_read_tokens=int(u.get("cache_read_tokens", 0)),
            cache_write_tokens=int(u.get("cache_write_tokens", 0)), cost_usd=float(u.get("cost_usd", 0.0)),
            transcript=outcome.transcript)
        self.control.finish_event(event["id"], "done" if outcome.status in FINISHED else "failed",
                                  handler=f"agent:{role}", episode_id=episode_id,
                                  note=f"{outcome.status}: {outcome.summary[:300]}")
        self._ensure_escalated(event, episode_id, outcome)
        return f"agent:{role}"

    def _context(self, event: dict[str, Any], role: str) -> dict[str, Any]:
        ctx: dict[str, Any] = {"role": role, "sim_now": self.pipe.now().isoformat()}
        entity = event.get("entity")
        if entity:
            e = get_entity(entity)
            ctx["entity"] = {"name": entity, "platform": e.platform, "location": e.location, "owner": e.owner,
                             "primary_key": list(e.primary_key), "order_by": e.order_by,
                             "contract_version": get_contract(self.control, entity)["version"],
                             "transform_version": get_transform(self.control, entity)["version"]}
            ctx["pending_approvals_for_entity"] = [
                {"id": a["id"], "op": a["op"], "why": a["why_gated"]} for a in self.control.approvals("pending")
                if a["params"].get("entity") == entity]
            ctx["open_incidents_for_entity"] = [
                {"id": i["id"], "kind": i.get("kind"), "title": i["title"]}
                for i in self.control.incidents("open", limit=100) if i["entity"] == entity][:10]
        return ctx

    def _ensure_escalated(self, event: dict[str, Any], episode_id: int, outcome: EpisodeOutcome) -> None:
        """No exception ends silently: an unfinished episode or a batch left held with nothing pending for a
        human becomes an incident."""
        problems = []
        if outcome.status not in FINISHED:
            problems.append(f"The agent episode ended with status {outcome.status}: {outcome.summary}")
        batch_id = event["payload"].get("batch_id")
        if batch_id:
            b = self.control.get_batch(batch_id)
            if b and b["status"] in HELD:
                pending = [a for a in self.control.approvals("pending")
                           if a["params"].get("batch_id") == batch_id or a["params"].get("entity") == b["entity"]]
                mine = [i for i in self.control.incidents("open", limit=200) if i["episode_id"] == episode_id]
                if not pending and not mine:
                    problems.append(f"Batch {batch_id} is still {b['status']} ({b['hold_reason']}) and nothing is "
                                    "waiting for a human decision.")
        if problems:
            self.control.open_incident(
                "high", f"Unresolved {event['type']}{' for ' + event['entity'] if event.get('entity') else ''} "
                        f"(episode #{episode_id})", "\n".join(problems), event.get("entity"), episode_id,
                "orchestrator", kind="pipeline")

    # ------------------------------------------------------------------ approvals
    def process_approvals(self) -> int:
        done = 0
        for a in self.control.approvals("approved"):
            res = self.registry.execute_approval(self.pipe, a)
            self.control.finish_approval(a["id"], "failed" if res.is_error else "executed", res.content)
            entity = a["params"].get("entity")
            follow: dict[str, Any] | None = None
            if not res.is_error and a["op"] in ("update_contract", "update_transform") and entity:
                held = self.pipe.held_batches(entity)
                if held:
                    r = self.pipe.process_batch(held[0]["batch_id"], actor=f"orchestrator (approval #{a['id']})")
                    follow = {"batch_id": r["batch_id"], "status": r["status"]}
            self.control.emit("approval.executed", entity, {
                "approval_id": a["id"], "op": a["op"], "status": "failed" if res.is_error else "executed",
                "result": res.content, "re_run": follow})
            done += 1
        return done

    def decide(self, approval_id: int, approve: bool, by: str) -> bool:
        return self.control.decide_approval(approval_id, "approved" if approve else "rejected", by)
