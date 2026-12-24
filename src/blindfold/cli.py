"""blindfold: command line for the platform.

    blindfold up                      start local Postgres, install specs, create and seed the sources
    blindfold demo                    run the guided chaos story end to end
    blindfold tick --chaos unit_change   advance the simulation one hour (then run the orchestrator)
    blindfold run [--watch]           sensors + events + agents until idle (or keep watching)
    blindfold status | events | episodes | episode ID | audit | incidents | approvals | specs ENTITY
    blindfold approve ID | reject ID  decide a parked request
    blindfold dashboard               web UI on http://127.0.0.1:8700
"""

from __future__ import annotations

import json
import logging
import shutil
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from .catalog import ENTITIES, MARTS, lineage
from .config import load_settings
from .contracts import install_defaults
from .platforms import Platforms

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="Blindfold: metadata-only agents that keep a multi-platform ETL healthy.")
console = Console()
AGENT_HELP = "auto (local Ollama model if ready, else heuristic) | ollama | claude | heuristic"
MODEL_HELP = "Model for the LLM engine, e.g. qwen3:4b-instruct for Ollama (default: blindfold.yaml)"


# ---------------------------------------------------------------------------- helpers
def _platforms(start_pg: bool = True) -> Platforms:
    settings = load_settings()
    p = Platforms.open(settings)
    if start_pg and p.pg_cluster.managed and not p.pg_cluster.is_running():
        if not p.pg_cluster.binaries_available():
            console.print("[red]Postgres binaries (initdb, pg_ctl) not found.[/] Install them "
                          "(brew install postgresql@16) or point BLINDFOLD_PG_DSN at a server "
                          "(docker compose up -d).")
            raise typer.Exit(1)
        p.pg_cluster.start()
    return p


def _orchestrator(p: Platforms, agent: Optional[str] = None, model: Optional[str] = None):
    from .orchestrator import Orchestrator

    if model:  # the model for whichever LLM engine runs
        if agent == "claude":
            p.settings.agent.model = model
        else:
            p.settings.ollama.model = model
    try:
        return Orchestrator(p, agent_mode=agent)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from None


def _agent_line(orch) -> str:
    if orch.mode == "claude":
        a = orch.settings.agent
        return (f"Agents: [bold]Claude[/] ({a.model}, effort {a.effort}, refusal fallback "
                f"{'on' if a.refusal_fallback else 'off'}) via {orch.mode_reason}")
    if orch.mode == "ollama":
        o = orch.settings.ollama
        return (f"Agents: [bold]{escape(o.model)}[/] via Ollama at {escape(o.url)}: open-weight, on this machine, "
                f"free [dim](thinking {'on' if o.think else 'off'}, context {o.num_ctx:,} tokens)[/]")
    if orch.mode_reason == "configured":
        return "Agents: [bold]offline heuristic[/] engine"
    why = escape(orch.mode_reason.removeprefix("auto: "))
    return f"Agents: [bold]offline heuristic[/] engine [dim](no local LLM: {why}; or use --agent claude)[/]"


def _require_seeded(p: Platforms) -> None:
    if not p.control.get_state("sim.seeded"):
        console.print("Not set up yet: run [bold]blindfold up[/] first.")
        raise typer.Exit(1)


def _stats_line(stats) -> str:
    keys = [k for k in stats if stats[k] and k not in ("events",)]
    return f"{stats.get('events', 0)} events · " + ", ".join(f"{k}={stats[k]}" for k in sorted(keys))


# ---------------------------------------------------------------------------- lifecycle
@app.command()
def up(seed: bool = typer.Option(True, help="Create and seed the simulated sources.")) -> None:
    """Start the private Postgres cluster, install contracts/specs, create and seed the sources."""
    from .simulator import Simulator

    p = _platforms(start_pg=True)
    p.pg_cluster.ensure_database()
    install_defaults(p.control)
    sim = Simulator(p)
    seeded = sim.seed() if seed else {}
    console.print(Panel.fit(
        f"Home: {p.settings.home}\n"
        f"Postgres: {'external ' + str(p.settings.pg_dsn) if p.settings.pg_dsn else f'private cluster on 127.0.0.1:{p.settings.pg_port}'}\n"
        f"Snowflake (fakesnow): {p.settings.snowflake_dir}\nDatabricks (Delta Lake): {p.settings.lakehouse_dir}\n"
        f"Landing zone: {p.settings.landing_dir}\n"
        + (f"Seeded: {seeded}" if seeded else "Sources already seeded.")
        + f"\n{_agent_line(_orchestrator(p))}",
        title="blindfold up", border_style="green"))
    console.print("Next: [bold]blindfold demo[/] (guided story) or [bold]blindfold run[/] then "
                  "[bold]blindfold tick --chaos <name>[/].")


@app.command()
def down() -> None:
    """Stop the private Postgres cluster (data is kept)."""
    p = _platforms(start_pg=False)
    if p.pg_cluster.managed:
        p.pg_cluster.stop()
        console.print("Postgres stopped.")
    else:
        console.print("Using an external Postgres; nothing to stop.")


@app.command()
def reset(yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation.")) -> None:
    """Stop Postgres and delete all local state (sources, lakehouse, warehouse, control plane)."""
    settings = load_settings()
    if not settings.home.exists():
        console.print("Nothing to reset.")
        return
    if not yes:
        typer.confirm(f"Delete {settings.home} and everything in it?", abort=True)
    p = Platforms.open(settings)
    if p.pg_cluster.managed:
        p.pg_cluster.stop()
    p.control.close()
    shutil.rmtree(settings.home)
    console.print(f"Deleted {settings.home}.")


# ---------------------------------------------------------------------------- running
@app.command()
def tick(chaos: str = typer.Option("", help="Comma-separated chaos to inject this hour (see `blindfold chaos`)."),
         count: int = typer.Option(1, min=1, max=48, help="How many simulated hours."),
         run: bool = typer.Option(True, help="Run the orchestrator after each hour."),
         agent: Optional[str] = typer.Option(None, help=AGENT_HELP),
         model: Optional[str] = typer.Option(None, help=MODEL_HELP)) -> None:
    """Advance the simulated sources by one hour (optionally with chaos), then let the platform react."""
    from .demo import Narrator
    from .simulator import Simulator

    p = _platforms()
    _require_seeded(p)
    sim = Simulator(p)
    orch = _orchestrator(p, agent, model) if run else None
    narrator = Narrator(orch, console) if orch else None
    names = [c.strip() for c in chaos.split(",") if c.strip()]
    for i in range(count):
        summary = sim.tick(names if i == 0 else [])
        console.rule(f"hour {summary['tick']} · until {summary['window'][1]}"
                     + (f" · chaos: {', '.join(summary['chaos'])}" if summary["chaos"] else ""))
        if orch:
            orch.run_until_idle()
            narrator.report()


@app.command()
def run(watch: bool = typer.Option(False, help="Keep polling."),
        interval: float = typer.Option(5.0, help="Seconds between polls with --watch."),
        agent: Optional[str] = typer.Option(None, help=AGENT_HELP),
        model: Optional[str] = typer.Option(None, help=MODEL_HELP)) -> None:
    """Poll sensors, execute approved requests and handle every pending event (playbooks and agents)."""
    from .demo import Narrator

    p = _platforms()
    _require_seeded(p)
    orch = _orchestrator(p, agent, model)
    console.print(_agent_line(orch))
    narrator = Narrator(orch, console)
    if watch:
        console.print(f"Watching every {interval}s (Ctrl-C to stop).")
        try:
            orch.watch(interval, on_cycle=lambda stats: narrator.report() if stats.get("events") else None)
        except KeyboardInterrupt:
            console.print("stopped.")
        return
    stats = orch.run_until_idle()
    narrator.report()
    console.print(f"[dim]{_stats_line(stats)}[/]")


@app.command()
def demo(agent: Optional[str] = typer.Option(None, help=AGENT_HELP),
         model: Optional[str] = typer.Option(None, help=MODEL_HELP),
         fresh: bool = typer.Option(False, help="Wipe local state first."),
         approve: bool = typer.Option(True, help="Approve parked requests at the end (play the human)."),
         step: bool = typer.Option(False, help="Wait for Enter before each simulated hour.")) -> None:
    """The guided story: initial load, quiet hours, then a dozen kinds of breakage, handled live."""
    from .demo import run_demo
    from .simulator import Simulator

    if fresh:
        reset(yes=True)
    p = _platforms()
    p.pg_cluster.ensure_database()
    install_defaults(p.control)
    sim = Simulator(p)
    if sim.seed():
        console.print("Seeded the sources.")
    elif p.control.get_state("sim.tick", 0):
        console.print("[yellow]The simulation has already run; use --fresh for a clean story.[/]")
    orch = _orchestrator(p, agent, model)
    console.print(_agent_line(orch))
    if orch.mode == "ollama":
        console.print("[dim]Each agent episode is a conversation with the local model; nothing leaves this machine "
                      "and it costs nothing. The whole story takes a while on a laptop (see README).[/]")
    if orch.mode == "claude":
        console.print("[dim]Each agent episode is a real Claude conversation; expect a few minutes and roughly "
                      "$3-8 for the whole story (each episode is capped by agent.max_episode_cost_usd).[/]")
    run_demo(orch, sim, console, approve=approve, pause=(lambda: input("[enter] next hour ")) if step else None)
    console.print("\nExplore: [bold]blindfold episodes[/], [bold]blindfold episode <id>[/], [bold]blindfold audit"
                  "[/], [bold]blindfold specs orders[/], [bold]blindfold dashboard[/]")


# ---------------------------------------------------------------------------- inspection
@app.command()
def status() -> None:
    """Datasets, held batches, approvals and incidents at a glance."""
    from .pipeline import Pipeline

    p = _platforms(start_pg=False)
    c = p.control
    pipe = Pipeline(p)
    sim_now = c.get_state("sim.now")
    console.print(f"Simulation clock: [bold]{sim_now or 'not started'}[/] (hour {c.get_state('sim.tick', 0)})")
    t = Table(title="Datasets", header_style="bold")
    for col in ("dataset", "platform", "location", "rows", "version"):
        t.add_column(col)
    for s in c.catalog_stats():
        t.add_row(s["dataset"], s["platform"], s["location"], str(s["row_count"]), str(s["version"] or ""))
    console.print(t)
    held = pipe.held_batches()
    if held:
        t = Table(title="Held / queued batches", header_style="bold")
        for col in ("batch", "status", "rows", "reason"):
            t.add_column(col, overflow="fold")
        for b in held:
            t.add_row(b["batch_id"], b["status"], str(b["row_count"]), b.get("hold_reason") or "")
        console.print(t)
    pending = c.approvals("pending")
    for a in pending:
        console.print(f"[yellow]approval #{a['id']}[/] {a['op']} by {a['actor']}: {a['why_gated']}")
    for i in c.incidents("open"):
        console.print(f"[red]incident #{i['id']}[/] [{i['severity']}] {i['title']}")
    eps = c.rows("SELECT engine, COUNT(*) AS n, COALESCE(SUM(cost_usd), 0) AS cost FROM episodes GROUP BY engine")
    by_engine = ", ".join(f"{e['engine']} {e['n']}" for e in eps)
    console.print(f"{sum(e['n'] for e in eps)} agent episodes so far" + (f" ({by_engine})" if eps else "")
                  + f", API cost ${sum(e['cost'] for e in eps):.2f}.")


@app.command()
def events(limit: int = 40, all_: bool = typer.Option(False, "--all", help="Include routine events.")) -> None:
    """Recent events and how they were handled."""
    p = _platforms(start_pg=False)
    t = Table(header_style="bold")
    for col in ("#", "type", "entity", "status", "handler", "note"):
        t.add_column(col, overflow="fold")
    for e in reversed(p.control.events(limit * (1 if all_ else 4))):
        if not all_ and e["type"] in ("source.changed", "file.landed", "silver.updated") and e["status"] != "failed":
            continue
        t.add_row(str(e["id"]), e["type"], e["entity"] or "", e["status"], e["handler"] or "",
                  escape((e["note"] or "")[:200]))
    console.print(t)


@app.command()
def episodes(limit: int = 30) -> None:
    """Agent episodes: which role handled which event, outcome, cost."""
    p = _platforms(start_pg=False)
    t = Table(header_style="bold")
    for col in ("#", "event", "role", "engine", "status", "ops", "tokens in/out", "cost", "summary"):
        t.add_column(col, overflow="fold")
    for ep in reversed(p.control.episodes(limit)):
        engine = ep["engine"] + (f" ({ep['model']})" if ep["model"] else "")
        t.add_row(str(ep["id"]), str(ep["event_id"]), ep["role"], engine, ep["status"], str(ep["tool_calls"]),
                  f"{ep['input_tokens']}/{ep['output_tokens']}", f"${ep['cost_usd']:.3f}",
                  escape((ep["summary"] or "")[:160]))
    console.print(t)


@app.command()
def episode(episode_id: int) -> None:
    """Full transcript of one episode: thinking, operations, results."""
    p = _platforms(start_pg=False)
    ep = p.control.get_episode(episode_id)
    if ep is None:
        console.print(f"No episode {episode_id}.")
        raise typer.Exit(1)
    if ep["engine"] == "claude":
        usage = (f"{ep['turns']} turns · {ep['tool_calls']} operations · in {ep['input_tokens']} / out "
                 f"{ep['output_tokens']} / cache read {ep['cache_read_tokens']} tokens · ${ep['cost_usd']:.4f}")
    elif ep["engine"] == "ollama":
        usage = (f"{ep['turns']} turns · {ep['tool_calls']} operations · prompt {ep['input_tokens']} (+"
                 f"{ep['cache_read_tokens']} cached) / out {ep['output_tokens']} tokens · local, free")
    else:
        usage = f"{ep['tool_calls']} operations"
    console.print(Panel.fit(f"role {ep['role']} · engine {ep['engine']} {ep['model'] or ''} · status {ep['status']}\n"
                            + usage, title=f"episode #{episode_id}"))
    for item in ep["transcript"]:
        kind = item.get("type")
        if kind == "event":
            console.print(Panel(escape(item.get("text", "")) + ("\n" + escape(json.dumps(item["payload"], indent=1))
                                                              if item.get("payload") else ""), title="event"))
        elif kind in ("thinking", "thought"):
            console.print(f"[magenta]{'thinking' if kind == 'thinking' else 'reasoning'}:[/] {escape(item['text'])}")
        elif kind == "text":
            console.print(f"[cyan]assistant:[/] {escape(item['text'])}")
        elif kind == "tool_use":
            console.print(f"[bold]→ {item['name']}[/] {escape(json.dumps(item.get('input'), default=str)[:1500])}")
        elif kind == "tool_result":
            content = item.get("content")
            text = content if isinstance(content, str) else json.dumps(content, default=str)
            style = "red" if item.get("status") in ("error", "denied") else \
                "yellow" if item.get("status") == "pending_approval" else "dim"
            console.print(f"  [{style}]← {item.get('status')}: {escape(text[:1200])}[/]")
        elif kind == "end":
            console.print(Panel(escape(item.get("text", "")), title=f"finished: {item.get('status')}"))
        elif kind in ("fallback", "warning"):
            console.print(f"[yellow]{kind}: {escape(item.get('text', ''))}[/]")


@app.command()
def audit(limit: int = 40, episode_id: Optional[int] = typer.Option(None, "--episode")) -> None:
    """The audit log: every operation any actor called, with the policy decision."""
    p = _platforms(start_pg=False)
    rows = p.control.audit_log(limit=limit, episode_id=episode_id)
    t = Table(header_style="bold")
    for col in ("#", "ts", "actor", "op", "decision", "risk", "reason / error"):
        t.add_column(col, overflow="fold")
    for r in (rows if episode_id else reversed(rows)):
        t.add_row(str(r["id"]), r["ts"][11:], r["actor"], r["op"], r["decision"], r["risk"],
                  escape((r["error"] or r["reason"] or "")[:180]))
    console.print(t)


@app.command()
def incidents(all_: bool = typer.Option(False, "--all", help="Include resolved incidents.")) -> None:
    """Incidents opened by agents, the orchestrator or sensors."""
    p = _platforms(start_pg=False)
    for i in reversed(p.control.incidents(None if all_ else "open", limit=100)):
        console.print(Panel(escape(i["details"] or "") + (f"\n\n[green]resolution:[/] {escape(i['resolution'])}"
                                                           if i.get("resolution") else ""),
                            title=f"#{i['id']} [{i['status']}] {i['severity']} {i.get('kind') or ''} · "
                                  f"{escape(i['title'])}", subtitle=f"opened by {i['opened_by']} at {i['opened_at']}"))


@app.command()
def approvals(all_: bool = typer.Option(False, "--all", help="Include decided requests.")) -> None:
    """Requests parked for a human decision."""
    p = _platforms(start_pg=False)
    rows = p.control.approvals(None if all_ else "pending")
    if not rows:
        console.print("No pending approvals.")
    for a in rows:
        params = a["params"]
        body = (f"[bold]{a['op']}[/] requested by {a['actor']}\nwhy it needs you: {escape(a['why_gated'] or '')}\n"
                f"agent's reason: {escape(a['reason'] or '')}\n"
                f"change: {escape(json.dumps(params.get('change_summary') or params.get('args'), default=str)[:1500])}")
        if params.get("evidence"):
            body += f"\ndry-run evidence: {escape(json.dumps(params['evidence'], default=str))}"
        console.print(Panel(body, title=f"approval #{a['id']} · {a['status']}"))


@app.command()
def approve(approval_id: int, run_now: bool = typer.Option(True, "--run/--no-run",
                                                          help="Execute it right away.")) -> None:
    """Approve a parked request (it is executed by the orchestrator, then held batches are re-run)."""
    _decide(approval_id, True, run_now)


@app.command()
def reject(approval_id: int) -> None:
    """Reject a parked request."""
    _decide(approval_id, False, False)


def _decide(approval_id: int, ok: bool, run_now: bool) -> None:
    from .demo import Narrator

    p = _platforms(start_pg=run_now)
    if not p.control.decide_approval(approval_id, "approved" if ok else "rejected", "human:cli"):
        console.print(f"Approval #{approval_id} is not pending.")
        raise typer.Exit(1)
    console.print(f"Approval #{approval_id} {'approved' if ok else 'rejected'}.")
    if run_now:
        orch = _orchestrator(p)
        narrator = Narrator(orch, console)
        orch.run_until_idle()
        narrator.report()


@app.command()
def specs(entity: str, kind: str = typer.Option("transform", help="transform | contract"),
          version: Optional[int] = None) -> None:
    """A spec (current or a given version) and its history."""
    if entity not in ENTITIES:
        console.print(f"Unknown entity; choose from {sorted(ENTITIES)}")
        raise typer.Exit(1)
    p = _platforms(start_pg=False)
    body = p.control.get_spec(entity, kind, version)
    console.print_json(json.dumps(body, default=str))
    t = Table(title=f"{entity} {kind} history", header_style="bold")
    for col in ("version", "author", "created", "reason"):
        t.add_column(col, overflow="fold")
    for h in p.control.spec_history(entity, kind, 50):
        t.add_row(f"v{h['version']}", h["author"], h["created_at"], escape(h["reason"] or ""))
    console.print(t)


@app.command()
def ops(role: Optional[str] = typer.Option(None, help="Only operations available to this role.")) -> None:
    """The operation catalog agents act through."""
    from .ops import build_registry
    from .policy import ROLES, Policy

    reg = build_registry(Policy(load_settings().policy))
    t = Table(header_style="bold")
    for col in ("operation", "kind", "risk", "roles", "description"):
        t.add_column(col, overflow="fold")
    for name in sorted(reg.ops):
        op = reg.ops[name]
        roles = [r for r in ROLES if r != "operator" and reg.policy.role_allows(r, name)]
        if role and role not in roles:
            continue
        short = {"schema_steward": "schema", "quality_steward": "quality", "sentinel": "sentinel"}
        t.add_row(name, "mutating" if op.mutating else "read", op.risk, ", ".join(short[r] for r in roles),
                  op.description.split(". ")[0].rstrip(".") + ".")
    console.print(t)


@app.command(name="chaos")
def chaos_list() -> None:
    """Chaos you can inject with `blindfold tick --chaos ...`."""
    from .simulator import CHAOS

    for name, desc in CHAOS.items():
        console.print(f"[bold]{name}[/]: {desc}")


@app.command(name="lineage")
def lineage_cmd() -> None:
    """Dataset lineage from sources to gold marts."""
    for a, b in lineage():
        console.print(f"{a} → {b}")
    for m in MARTS.values():
        console.print(f"[dim]gold.{m.name.lower()}: {m.description}[/]")


@app.command()
def call(op: str, args: str = typer.Argument("{}", help="JSON arguments")) -> None:
    """Call an operation yourself as the human operator (audited, not gated)."""
    from .ops import OpContext, build_registry
    from .pipeline import Pipeline
    from .policy import Policy

    p = _platforms()
    reg = build_registry(Policy(p.settings.policy))
    ctx = OpContext(pipeline=Pipeline(p), actor="human:cli", role="operator")
    res = reg.call(ctx, op, json.loads(args))
    console.print_json(res.text())
    if res.is_error:
        raise typer.Exit(1)


@app.command()
def dashboard(host: str = "127.0.0.1", port: int = 8700) -> None:
    """Web dashboard: pipeline map, live events, agent transcripts, approvals."""
    import uvicorn

    from .dashboard import create_app

    settings = load_settings()
    console.print(f"Dashboard on http://{host}:{port}  (reads {settings.control_db})")
    uvicorn.run(create_app(settings), host=host, port=port, log_level="warning")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    app()


if __name__ == "__main__":
    main()
