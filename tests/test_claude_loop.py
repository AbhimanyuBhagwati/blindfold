"""The Claude agent's tool-use loop, against a scripted client and a stub registry (no network)."""

from __future__ import annotations

import pytest
from fakes import FakeClient, StubRegistry, message, stub_ctx, text, thinking, tool, usage

from blindfold.agents.claude import FALLBACK_BETA, NUDGE, ClaudeAgent
from blindfold.config import AgentSettings

EVENT = {"id": 7, "type": "schema.drift", "entity": "customers", "created_at": "2026-12-01T04:00:05",
         "payload": {"batch_id": "customers-1", "added": [{"name": "loyalty_tier", "type": "string"}]}}
CONTEXT = {"role": "schema_steward", "sim_now": "2026-12-01T04:00:00"}


def run(script, **settings):
    registry = StubRegistry()
    client = FakeClient(script)
    agent = ClaudeAgent(registry, AgentSettings(**settings), client=client)
    return agent.run(stub_ctx(), EVENT, CONTEXT), registry, client


FINISH = tool("finish_episode", {"outcome": "resolved", "summary": "added loyalty_tier"})


def test_happy_path_and_request_shape():
    out, reg, client = run([
        message(thinking("look at the batch first"), tool("get_batch", {"batch_id": "customers-1"}, id="t1")),
        message(text("done"), FINISH),
    ])
    assert out.status == "resolved" and out.summary == "added loyalty_tier"
    assert [c[0] for c in reg.calls] == ["get_batch", "finish_episode"]
    first, second = client.requests
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert first["output_config"] == {"effort": "medium"} and first["cache_control"] == {"type": "ephemeral"}
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(t["eager_input_streaming"] for t in first["tools"])
    results = second["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1"] and "is_error" not in results[0]
    assert out.usage["turns"] == 2 and out.usage["cost_usd"] > 0
    kinds = [t["type"] for t in out.transcript]
    assert kinds[0] == "event" and "thinking" in kinds and kinds[-1] == "end"


def test_failed_operations_go_back_as_is_error_in_one_message():
    out, reg, client = run([
        message(tool("get_batch", {"batch_id": "customers-1"}, id="a"),
                tool("update_contract", {"entity": "customers"}, id="b")),
        message(FINISH),
    ])
    results = client.requests[1]["messages"][-1]["content"]
    assert [(r["tool_use_id"], r.get("is_error", False)) for r in results] == [("a", False), ("b", True)]
    assert out.status == "resolved"


def test_refusal_ends_the_episode():
    out, reg, _ = run([message(text("I can't help with that."), stop="refusal", category="cyber")])
    assert out.status == "refused" and "cyber" in out.summary and reg.calls == []


def test_truncated_tool_input_is_never_executed():
    out, reg, _ = run([message(tool("update_contract", {"entity": "cust"}), stop="max_tokens")])
    assert out.status == "error" and reg.calls == []


def test_cost_budget_stops_before_running_tools():
    out, reg, _ = run([message(tool("get_batch", {"batch_id": "x"}), use=usage(inp=50_000))],
                      max_episode_cost_usd=0.05)
    assert out.status == "budget_exhausted" and reg.calls == []


def test_turn_limit():
    out, _, client = run([message(tool("get_batch", {"batch_id": "x"})) for _ in range(3)], max_turns=3)
    assert out.status == "budget_exhausted" and len(client.requests) == 3


def test_nudges_once_then_fails():
    out, reg, client = run([message(text("all good"), stop="end_turn"), message(text("really"), stop="end_turn")])
    assert client.requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}
    assert out.status == "failed" and out.summary == "really"


def test_pause_turn_and_unparseable_input_are_retried():
    out, _, client = run([ValueError("Unable to parse tool parameter JSON"), message(stop="pause_turn"),
                          message(FINISH)])
    assert out.status == "resolved" and len(client.requests) == 3
    assert any(t["type"] == "warning" for t in out.transcript)


def test_refusal_fallback_can_be_turned_off():
    _, _, client = run([message(FINISH)], refusal_fallback=False)
    assert "betas" not in client.requests[0] and "fallbacks" not in client.requests[0]


@pytest.mark.parametrize("bad", [3, 4])
def test_repeated_unparseable_input_gives_up(bad):
    out, _, _ = run([ValueError("bad json")] * bad + [message(FINISH)])
    assert out.status == "error"
