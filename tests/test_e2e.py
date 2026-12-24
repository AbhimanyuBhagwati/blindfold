"""End to end on the real local platforms (private Postgres, fakesnow, Delta Lake, CSV landing zone):
the chaos story with the heuristic agents, the registry's guardrails, the blindfold guarantee, and one
Claude episode driven by a scripted client through the real operation catalog."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace as NS

import pytest
from conftest import free_port, requires_postgres
from fakes import FakeClient, FakeOllama, message, ollama_reply, thinking, tool

from blindfold.config import load_settings
from blindfold.contracts import install_defaults
from blindfold.demo import TIMELINE
from blindfold.ops import OpContext
from blindfold.orchestrator import Orchestrator
from blindfold.platforms import Platforms
from blindfold.simulator import Simulator

pytestmark = requires_postgres


def make_world(home):
    settings = load_settings(config_path=home / "absent.yaml", home=home)
    settings.pg_port, settings.pg_dsn = free_port(), None
    p = Platforms.open(settings)
    p.pg_cluster.start()
    p.pg_cluster.ensure_database()
    install_defaults(p.control)
    sim = Simulator(p)
    sim.seed()
    return NS(p=p, sim=sim, control=p.control)


@pytest.fixture(scope="module")
def story(tmp_path_factory):
    w = make_world(tmp_path_factory.mktemp("story"))
    try:
        w.orch = Orchestrator(w.p, agent_mode="heuristic")
        w.orch.run_until_idle()
        for chaos, _ in TIMELINE:
            w.sim.tick(chaos)
            w.orch.run_until_idle()
        w.parked = w.control.approvals("pending")
        for a in w.parked:
            w.orch.decide(a["id"], True, "human:test")
        w.orch.run_until_idle()
        w.sim.tick([])
        w.orch.run_until_idle()
        yield w
    finally:
        w.p.pg_cluster.stop()


def rules_of(control, entity):
    return control.get_spec(entity, "transform")["rules"]


# ---------------------------------------------------------------- the story
def test_every_breakage_is_fixed_or_escalated(story):
    c = story.control
    assert story.orch.pipe.held_batches() == []
    episodes = c.episodes(500)
    assert len(episodes) >= 12
    assert {e["status"] for e in episodes} <= {"resolved", "escalated"}
    assert not [i for i in c.incidents("open", limit=500) if i["opened_by"] == "orchestrator"]


def test_what_the_agents_changed(story):
    c = story.control
    customers = c.get_spec("customers", "contract")
    assert "loyalty_tier" in [col["name"] for col in customers["columns"]]                   # new_column
    assert c.get_spec("campaign_touches", "contract")["column_mappings"] == {"medium": "channel"}  # rename
    orders = c.get_spec("orders", "contract")
    assert next(col for col in orders["columns"] if col["name"] == "quantity")["type"] == "double"  # type_change
    status = next(ch for ch in orders["checks"] if ch["id"] == "status_values")
    assert "refunded" in status["values"]                                       # enum_drift, human-approved
    order_rules = {(r["type"], r.get("column")) for r in rules_of(c, "orders")}
    assert ("mask_pii", "notes") in order_rules                                 # pii_leak
    assert ("scale", "total_amount") in order_rules                             # unit_change
    assert any(r["type"] == "quarantine_if" for r in rules_of(c, "orders"))     # negative_values
    assert any(r["type"] == "dedupe" for r in rules_of(c, "web_events"))        # duplicates
    parse = next(r for r in rules_of(c, "products") if r["type"] == "parse_timestamp")
    assert any(f.startswith("%d/%m/%Y") for f in parse["formats"])              # date_format
    assert {a["op"] for a in story.parked} == {"release_batch", "update_contract"}
    assert {a["status"] for a in c.approvals()} == {"executed"}


def test_gold_reconciles_after_the_hand_edit(story):
    c = story.control
    assert any(i["kind"] == "gold" for i in c.incidents(limit=500))             # warehouse_edit was noticed
    for mart in ("DAILY_REVENUE", "CUSTOMER_360", "PRODUCT_SALES"):
        assert story.orch.pipe.verify_gold(mart)["ok"], mart


def test_freshness_breaches_were_explained_and_closed(story):
    fresh = [i for i in story.control.incidents(limit=500) if i["kind"] == "freshness"]
    assert {i["entity"] for i in fresh} >= {"campaign_touches"}                 # stale_source
    assert all(i["status"] == "resolved" for i in fresh)


def test_agents_never_saw_a_record(story):
    """The blindfold guarantee: no email address or phone number from the sources reached any transcript, audit
    entry or event, even with PII leaking into order notes and new columns appearing."""
    c = story.control
    seen = json.dumps([c.get_episode(e["id"])["transcript"] for e in c.episodes(500)], default=str)
    seen += json.dumps(c.audit_log(limit=10_000), default=str) + json.dumps(c.events(10_000), default=str)
    assert "@example.com" not in seen
    assert not re.search(r"\+1-555-\d{3}-\d{4}", seen)


# ---------------------------------------------------------------- guardrails
def test_registry_guardrails(story):
    c, orch = story.control, story.orch
    batch = c.batches("orders", "published", limit=1)[0]["batch_id"]
    ep = c.start_episode(None, "quality_steward", "test")
    ctx = OpContext(pipeline=orch.pipe, actor=f"agent:quality_steward#{ep}", role="quality_steward", episode_id=ep)
    call = lambda op, **args: orch.registry.call(ctx, op, args)  # noqa: E731

    r = call("pause_source", entity="orders", reason="the quality steward may not pause sources")
    assert r.status == "denied" and "not available" in r.text()
    r = call("update_transform", entity="orders", transform_changes={"upsert": []})
    assert r.is_error and "reason" in r.text()

    pk_rewrite = {"upsert": [{"type": "scale", "column": "order_id", "factor": 2}]}
    r = call("update_transform", entity="orders", transform_changes=pk_rewrite, reason="double every order id")
    assert r.is_error and "dry-run" in r.text()
    assert not call("dry_run_batch", batch_id=batch, transform_changes=pk_rewrite).is_error
    r = call("update_transform", entity="orders", transform_changes=pk_rewrite, reason="double every order id")
    assert r.status == "denied" and "primary key" in r.text()

    status = next(ch for ch in c.get_spec("orders", "contract")["checks"] if ch["id"] == "status_values")
    looser = {"upsert": [dict(status, values=status["values"] + ["returned"])]}
    assert not call("dry_run_batch", batch_id=batch, check_changes=looser).is_error
    r = call("update_contract", entity="orders", check_changes=looser, reason="accept 'returned' as a status")
    assert r.status == "pending_approval"
    approval = r.content["approval_id"]
    assert c.get_spec("orders", "contract")["version"] == status_version(c)  # nothing changed yet

    # Someone changes the contract while the request waits: the approval is now stale and must not apply.
    op_ctx = OpContext(pipeline=orch.pipe, actor="human:test", role="operator")
    assert not orch.registry.call(op_ctx, "update_contract", {
        "entity": "orders", "schema_changes": {"ignore_columns": ["debug_flag"]},
        "reason": "operator change in between"}).is_error
    orch.decide(approval, True, "human:test")
    orch.process_approvals()
    done = c.get_approval(approval)
    assert done["status"] == "failed" and "stale approval" in json.dumps(done["result"])
    assert "returned" not in next(ch for ch in c.get_spec("orders", "contract")["checks"]
                                  if ch["id"] == "status_values")["values"]
    decisions = {a["decision"] for a in c.audit_log(episode_id=ep)}
    assert {"denied", "pending_approval", "ok"} <= decisions


def status_version(c):
    return c.spec_history("orders", "contract", 1)[0]["version"]


# ---------------------------------------------------------------- Claude, scripted
class ScriptedSteward:
    """Plays the model: handles customers' new column the way the prompt asks (inspect, dry-run, apply, retry)."""

    def __init__(self) -> None:
        self.tool_errors: list[str] = []

    def __call__(self, messages):
        opening = messages[0]["content"]
        if "schema.drift" not in opening:
            return message(tool("finish_episode", {"outcome": "no_action", "summary": "not my event"}))
        batch = re.search(r'"batch_id": "([^"]+)"', opening).group(1)
        last = messages[-1]["content"]
        if isinstance(last, list):
            self.tool_errors += [r["content"] for r in last if r.get("is_error")]
        add = {"add_columns": [{"name": "loyalty_tier", "type": "string"}]}
        turn = sum(1 for m in messages if m["role"] == "assistant")
        steps = [
            lambda: message(thinking("A new column arrived; look at the batch and the contract."),
                            tool("get_batch", {"batch_id": batch}), tool("get_contract", {"entity": "customers"})),
            lambda: message(tool("profile_batch", {"batch_id": batch, "columns": ["loyalty_tier"]})),
            lambda: message(tool("dry_run_batch", {"batch_id": batch, "schema_changes": add})),
            lambda: message(tool("update_contract", {"entity": "customers", "schema_changes": add,
                                                     "reason": "loyalty_tier is a new categorical, non-PII column"})),
            lambda: message(tool("retry_batch", {"batch_id": batch, "reason": "contract v2 accepts the batch"})),
            lambda: message(tool("finish_episode", {"outcome": "resolved",
                                                    "summary": "customers: added loyalty_tier; batch published"})),
        ]
        return steps[turn]()


def test_claude_episode_through_the_real_catalog(tmp_path):
    w = make_world(tmp_path / "claude")
    try:
        steward = ScriptedSteward()
        client = FakeClient(steward)
        orch = Orchestrator(w.p, agent_mode="claude", client=client)
        orch.run_until_idle()
        assert client.requests == []                         # clean data never wakes an agent
        w.sim.tick(["new_column"])
        orch.run_until_idle()

        ep = w.control.episodes(1)[0]
        assert (ep["engine"], ep["status"], ep["model"]) == ("claude", "resolved", "claude-opus-5-5")
        assert ep["tool_calls"] == 7 and ep["cost_usd"] > 0 and steward.tool_errors == []
        contract = w.control.get_spec("customers", "contract")
        assert "loyalty_tier" in [col["name"] for col in contract["columns"]]
        assert w.control.spec_history("customers", "contract", 1)[0]["author"] == f"agent:schema_steward#{ep['id']}"
        assert w.control.batches("customers", limit=1)[0]["status"] == "published"
        assert w.control.incidents("open") == []

        first = client.requests[0]
        names = [t["name"] for t in first["tools"]]
        assert names == sorted(names) and "update_contract" in names and "rollback_dataset" not in names
        assert "BLINDFOLD RULE" in first["system"][0]["text"]
        profile = json.loads(client.requests[2]["messages"][-1]["content"][0]["content"])  # profile_batch's result
        tier = profile["columns"]["loyalty_tier"]
        assert tier["type"] == "string" and "domain" in tier  # categorical, non-PII: its value domain is shown
    finally:
        w.p.pg_cluster.stop()


class ScriptedOllamaSteward:
    """The same steward in Ollama's chat format; one call sends its arguments as a JSON string, as some models do."""

    def __call__(self, messages):
        opening = messages[1]["content"]  # messages[0] is the system prompt
        if "schema.drift" not in opening:
            return ollama_reply(("finish_episode", {"outcome": "no_action", "summary": "not my event"}))
        batch = re.search(r'"batch_id": "([^"]+)"', opening).group(1)
        add = {"add_columns": [{"name": "loyalty_tier", "type": "string"}]}
        turn = sum(1 for m in messages if m["role"] == "assistant")
        steps = [
            lambda: ollama_reply(("get_batch", {"batch_id": batch}), ("get_contract", {"entity": "customers"}),
                                 thinking="A new column arrived; look at the batch and the contract."),
            lambda: ollama_reply(("profile_batch", json.dumps({"batch_id": batch, "columns": ["loyalty_tier"]}))),
            lambda: ollama_reply(("dry_run_batch", {"batch_id": batch, "schema_changes": add})),
            lambda: ollama_reply(("update_contract", {"entity": "customers", "schema_changes": add,
                                                       "reason": "loyalty_tier is a new categorical, non-PII column"})),
            lambda: ollama_reply(("retry_batch", {"batch_id": batch, "reason": "contract v2 accepts the batch"})),
            lambda: ollama_reply(("finish_episode", {"outcome": "resolved",
                                                     "summary": "customers: added loyalty_tier; batch published"})),
        ]
        return steps[turn]()


def test_ollama_episode_through_the_real_catalog(tmp_path):
    w = make_world(tmp_path / "ollama")
    try:
        client = FakeOllama(ScriptedOllamaSteward())
        orch = Orchestrator(w.p, agent_mode="ollama", client=client)
        orch.run_until_idle()
        assert client.requests == []                         # clean data never wakes an agent
        w.sim.tick(["new_column"])
        orch.run_until_idle()

        ep = w.control.episodes(1)[0]
        assert (ep["engine"], ep["status"]) == ("ollama", "resolved") and ep["model"] == w.p.settings.ollama.model
        assert ep["tool_calls"] == 7 and ep["cost_usd"] == 0 and ep["turns"] == 6
        results = [m for m in client.requests[-1]["messages"] if m["role"] == "tool"]
        assert len(results) == 6 and not [m["content"] for m in results if "error" in json.loads(m["content"])]
        contract = w.control.get_spec("customers", "contract")
        assert "loyalty_tier" in [col["name"] for col in contract["columns"]]
        assert w.control.spec_history("customers", "contract", 1)[0]["author"] == f"agent:schema_steward#{ep['id']}"
        assert w.control.batches("customers", limit=1)[0]["status"] == "published"
        assert w.control.incidents("open") == []

        first = client.requests[0]
        names = [t["function"]["name"] for t in first["tools"]]
        assert names == sorted(names) and "update_contract" in names and "rollback_dataset" not in names
        assert all(set(t["function"]) == {"name", "description", "parameters"} for t in first["tools"])
        assert "BLINDFOLD RULE" in first["messages"][0]["content"]
        transcript = w.control.get_episode(ep["id"])["transcript"]
        assert [t["type"] for t in transcript[:2]] == ["event", "thinking"]
    finally:
        w.p.pg_cluster.stop()
