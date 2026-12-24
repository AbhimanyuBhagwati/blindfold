"""The guided demo: a day in the life of the platform, one simulated hour per step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from rich.console import Console
from rich.table import Table

from .orchestrator import Orchestrator
from .policy import ROLES
from .simulator import Simulator

QUIET = "A quiet hour: orders, customers, CRM touches, clickstream and supplier files arrive as usual."

TIMELINE: list[tuple[list[str], str]] = [
    ([], QUIET),
    ([], QUIET),
    ([], QUIET),
    (["new_column", "rename_column"],
     "The app team ships loyalty tiers (new column); the CRM team renames CHANNEL to MEDIUM in Snowflake."),
    (["pii_leak", "duplicates"],
     "Support starts pasting customer emails and phone numbers into order notes; the web tier replays events."),
    (["type_change", "date_format"],
     "orders.quantity becomes NUMERIC(10,2); a supplier switches its CSVs to DD/MM/YYYY HH:MM."),
    (["unit_change"], "The shop app starts writing order amounts in cents."),
    (["negative_values", "volume_drop"], "A refund bug writes negative amounts; the web tier has an outage."),
    (["enum_drift", "null_spike"],
     "Order statuses arrive in mixed case (soon with a new 'refunded' status); half the new customers have no email."),
    (["warehouse_edit", "stale_source"],
     "An analyst hand-edits US revenue in Snowflake; the CRM load job stops."),
    ([], QUIET),
    ([], QUIET),
    ([], QUIET),
]

ROUTINE = ("source.changed", "file.landed", "silver.updated")
ICON = {"resolved": "[green]✔ resolved[/]", "escalated": "[yellow]⚑ escalated[/]", "no_action": "[dim]· no action[/]"}


@dataclass
class Narrator:
    orch: Orchestrator
    console: Console
    last_event: int = 0
    last_publish: int = 0

    def __post_init__(self) -> None:
        c = self.orch.control
        # Report everything still waiting to be handled (e.g. emitted by `blindfold call`) plus what comes next.
        first_pending = (c.row("SELECT MIN(id) AS m FROM events WHERE status IN ('pending', 'processing')")
                         or {}).get("m")
        self.last_event = first_pending - 1 if first_pending else \
            (c.row("SELECT MAX(id) AS m FROM events") or {}).get("m") or 0
        self.last_publish = (c.row("SELECT MAX(id) AS m FROM publishes") or {}).get("m") or 0

    def report(self) -> None:
        c = self.orch.control
        events = c.events_after(self.last_event)
        pubs = c.rows("SELECT mart, status FROM publishes WHERE id > ?", (self.last_publish,))
        if events:
            self.last_event = events[-1]["id"]
        if pubs:
            self.last_publish = (c.row("SELECT MAX(id) AS m FROM publishes") or {}).get("m") or self.last_publish
        changed = sorted({e["entity"] for e in events if e["type"] in ("source.changed", "file.landed")})
        published = sum(1 for e in events if e["type"] == "silver.updated")
        marts = sorted({p["mart"].lower() for p in pubs if p["status"] == "published"})
        line = f"  [dim]ingested {', '.join(changed) or 'nothing'}; {published} batch(es) published to silver"
        line += f"; gold rebuilt: {', '.join(marts)}[/]" if marts else "[/]"
        self.console.print(line)
        for e in events:
            if e["type"] in ROUTINE and e["status"] in ("done", "coalesced"):
                continue
            self._event_line(e)

    def _event_line(self, e: dict[str, Any]) -> None:
        who = e["entity"] or "platform"
        if e["handler"] and e["handler"].startswith("agent:") and e["episode_id"]:
            ep = self.orch.control.get_episode(e["episode_id"])
            role = ROLES[ep["role"]]["title"]
            cost = f", ${ep['cost_usd']:.3f}" if ep["cost_usd"] else ""
            self.console.print(f"  [bold]{e['type']}[/] · {who} → {role} (episode #{ep['id']}, "
                               f"{ep['tool_calls']} ops{cost}): {ICON.get(ep['status'], ep['status'])}")
            self.console.print(f"    [italic]{ep['summary']}[/]", highlight=False)
        elif e["status"] == "coalesced" and e["handler"] and e["handler"].startswith("agent:"):
            self.console.print(f"  [dim]{e['type']} · {who}: {e['note']}[/]")
        elif e["type"] == "freshness.recovered":
            self.console.print(f"  [green]✔ {who} is fresh again[/] [dim]({e['note']})[/]")
        elif e["type"] == "approval.executed":
            p = e["payload"]
            follow = f"; re-ran {p['re_run']['batch_id']} -> {p['re_run']['status']}" if p.get("re_run") else ""
            self.console.print(f"  [green]✔ approval #{p['approval_id']} ({p['op']}) {p['status']}[/]{follow}")
        elif e["status"] == "failed":
            self.console.print(f"  [red]✘ {e['type']} · {who}: {e['note']}[/]")
        else:
            self.console.print(f"  [dim]{e['type']} · {who}: {e['status']} {e['note'] or ''}[/]")


def run_demo(orch: Orchestrator, sim: Simulator, console: Console, approve: bool = True,
             pause: Callable[[], None] | None = None) -> None:
    narrator = Narrator(orch, console)
    console.rule("[bold]Initial load")
    orch.run_until_idle()
    narrator.report()
    for i, (chaos, caption) in enumerate(TIMELINE, start=1):
        if pause:
            pause()
        summary = sim.tick(chaos)
        console.rule(f"[bold]Hour {summary['tick']}[/] · {summary['window'][1][11:16]} simulated"
                     + (f" · chaos: {', '.join(chaos)}" if chaos else ""))
        console.print(f"[cyan]{caption}[/]")
        orch.run_until_idle()
        narrator.report()

    pending = orch.control.approvals("pending")
    console.rule("[bold]Human review")
    if not pending:
        console.print("Nothing is waiting for a human.")
    for a in pending:
        console.print(f"  approval #{a['id']}: [bold]{a['op']}[/] requested by {a['actor']}\n"
                      f"    why it needs you: {a['why_gated']}\n    agent's reason: {a['reason']}", highlight=False)
        if approve:
            orch.decide(a["id"], True, "human:demo")
            console.print(f"    [green]approved[/] (demo runs with --approve)")
    if pending and approve:
        orch.run_until_idle()
        narrator.report()
        summary = sim.tick([])
        console.rule(f"[bold]Hour {summary['tick']}[/] · {summary['window'][1][11:16]} simulated")
        console.print(f"[cyan]{QUIET}[/]")
        orch.run_until_idle()
        narrator.report()
    elif pending:
        console.print("Decide them with [bold]blindfold approve <id>[/] / [bold]blindfold reject <id>[/] "
                      "or in the dashboard, then [bold]blindfold run[/].")
    print_summary(orch, console)


def print_summary(orch: Orchestrator, console: Console) -> None:
    c = orch.control
    console.rule("[bold]What the agents did")
    eps = list(reversed(c.episodes(200)))
    t = Table(show_lines=False, header_style="bold")
    for col in ("#", "event", "entity", "role", "engine", "outcome", "ops", "cost"):
        t.add_column(col)
    for ep in eps:
        ev = c.row("SELECT type, entity FROM events WHERE id = ?", (ep["event_id"],)) or {}
        t.add_row(str(ep["id"]), ev.get("type", "?"), ev.get("entity") or "-", ROLES[ep["role"]]["title"],
                  ep["engine"] + (f" ({ep['model']})" if ep["model"] else ""), ep["status"], str(ep["tool_calls"]),
                  f"${ep['cost_usd']:.3f}" if ep["cost_usd"] else "-")
    console.print(t)

    specs = c.rows("SELECT entity, kind, version, author, reason FROM specs WHERE version > 1 ORDER BY created_at, "
                   "entity, kind, version")
    t = Table(title="Pipeline definition changes (versioned specs)", header_style="bold")
    for col in ("entity", "spec", "version", "author", "reason"):
        t.add_column(col, overflow="fold")
    for s in specs:
        t.add_row(s["entity"], s["kind"], f"v{s['version']}", s["author"], (s["reason"] or "")[:140])
    console.print(t)

    t = Table(title="Approvals", header_style="bold")
    for col in ("#", "op", "status", "why it needed a human"):
        t.add_column(col, overflow="fold")
    for a in reversed(c.approvals()):
        t.add_row(str(a["id"]), a["op"], a["status"], a["why_gated"] or "")
    console.print(t)

    t = Table(title="Incidents", header_style="bold")
    for col in ("#", "status", "severity", "kind", "title"):
        t.add_column(col, overflow="fold")
    for i in reversed(c.incidents(limit=200)):
        t.add_row(str(i["id"]), i["status"], i["severity"], i.get("kind") or "", i["title"])
    console.print(t)

    held = orch.pipe.held_batches()
    total = c.row("SELECT COUNT(*) AS n, COALESCE(SUM(cost_usd), 0) AS cost, COALESCE(SUM(tool_calls), 0) AS ops "
                  "FROM episodes")
    audits = c.row("SELECT COUNT(*) AS n FROM audit")["n"]
    console.print(f"\n[bold]{total['n']}[/] agent episodes, [bold]{total['ops']}[/] operations "
                  f"([bold]{audits}[/] audit entries), agent cost [bold]${total['cost']:.2f}[/]; "
                  f"{len(held)} batch(es) still held.")
