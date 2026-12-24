"""The local engine: Ollama's chat API driving the tool loop, against a scripted client (no server needed)."""

from __future__ import annotations

import pytest
from fakes import FakeOllama, StubRegistry, ollama_reply, stub_ctx

from blindfold.agents.ollama import BAD_CALL, NUDGE, TRIMMED, OllamaAgent, OllamaError, ollama_status
from blindfold.config import AgentSettings, OllamaSettings, load_settings, ollama_url
from blindfold.orchestrator import Orchestrator

EVENT = {"id": 7, "type": "schema.drift", "entity": "customers", "created_at": "2026-12-01T04:00:05",
         "payload": {"batch_id": "customers-1"}}
CONTEXT = {"role": "schema_steward", "sim_now": "2026-12-01T04:00:00"}
FINISH = ("finish_episode", {"outcome": "resolved", "summary": "added loyalty_tier"})


def run(script, max_turns=16, **cfg):
    registry, client = StubRegistry(), FakeOllama(script)
    agent = OllamaAgent(registry, AgentSettings(max_turns=max_turns), OllamaSettings(**cfg), client=client)
    return agent.run(stub_ctx(), EVENT, CONTEXT), registry, client


def test_happy_path_and_request_shape():
    out, reg, client = run([
        ollama_reply(("get_batch", {"batch_id": "customers-1"}), thinking="check the batch", prompt=2000),
        ollama_reply(FINISH, prompt=2300, cached=1990, out=40),
    ])
    assert out.status == "resolved" and [c[0] for c in reg.calls] == ["get_batch", "finish_episode"]
    first, second = client.requests
    assert first["model"] == "qwen3.6:35b" and first["stream"] is False and first["think"] is True
    assert first["options"]["num_ctx"] == 32768 and first["options"]["num_predict"] == 8192
    assert first["messages"][0]["role"] == "system" and "BLINDFOLD RULE" in first["messages"][0]["content"]
    assert {t["type"] for t in first["tools"]} == {"function"}
    assert first["tools"][0]["function"]["parameters"] == {"type": "object"}
    tool_msg = second["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "get_batch" and "held_schema" in tool_msg["content"]
    assert second["messages"][-2]["tool_calls"][0]["function"]["name"] == "get_batch"
    assert out.usage["input_tokens"] == 2000 + 310 and out.usage["cache_read_tokens"] == 1990
    assert out.usage["cost_usd"] == 0.0
    assert any(t["type"] == "thinking" for t in out.transcript)


def test_failed_operations_are_fed_back():
    out, reg, client = run([
        ollama_reply(("update_contract", {"entity": "customers"})),
        ollama_reply(FINISH),
    ])
    assert "no dry run" in client.requests[1]["messages"][-1]["content"]
    assert out.status == "resolved"


def test_json_string_arguments_are_parsed_and_garbage_is_refused():
    out, reg, _ = run([
        ollama_reply(("get_batch", '{"batch_id": "customers-1"}'), ("get_batch", "{not json")),
        ollama_reply(FINISH),
    ])
    assert reg.calls[0] == ("get_batch", {"batch_id": "customers-1"}) and reg.calls[1] == ("get_batch", "{not json")
    assert out.status == "resolved"


def test_truncated_response_is_never_executed():
    out, reg, _ = run([ollama_reply(("update_contract", {"entity": "cust"}), done="length")])
    assert out.status == "error" and reg.calls == []


def test_nudges_once_then_fails():
    out, _, client = run([ollama_reply(content="all good"), ollama_reply(content="really")])
    assert client.requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}
    assert out.status == "failed" and out.summary == "really"


QWEN_XML = OllamaError("Ollama /api/chat returned HTTP 500: expected element type <function> but have <parameter>",
                       status=500)
RUNNER = OllamaError("Ollama /api/chat returned HTTP 500: model runner has unexpectedly stopped", status=500)


def test_malformed_tool_calls_are_sent_back_and_retried():
    out, reg, client = run([QWEN_XML, ollama_reply(FINISH)])
    nudge = client.requests[1]["messages"][-1]
    assert nudge["role"] == "user" and nudge["content"] == BAD_CALL.format(
        error="expected element type <function> but have <parameter>")
    assert out.status == "resolved" and [c[0] for c in reg.calls] == ["finish_episode"]
    assert any(t["type"] == "warning" and "malformed tool call" in t["text"] for t in out.transcript)


def test_other_server_errors_are_retried_as_is():
    out, _, client = run([RUNNER, ollama_reply(FINISH)])
    assert client.requests[0]["messages"] == client.requests[1]["messages"] and out.status == "resolved"


def test_retries_are_bounded_per_streak_and_keep_the_transcript():
    out, _, _ = run([QWEN_XML, ollama_reply(("get_batch", {"batch_id": "b"})), QWEN_XML, RUNNER,
                     ollama_reply(FINISH)])
    assert out.status == "resolved"  # two in a row, then a success: the streak starts over
    out, reg, _ = run([ollama_reply(("get_batch", {"batch_id": "b"})), QWEN_XML, QWEN_XML, QWEN_XML])
    assert out.status == "error" and "expected element type" in out.summary
    assert [t["type"] for t in out.transcript][-1] == "end" and reg.calls == [("get_batch", {"batch_id": "b"})]
    assert any(t["type"] == "tool_result" for t in out.transcript)


def test_models_without_thinking_continue_without_it():
    no_think = OllamaError('Ollama /api/chat returned HTTP 400: "llama3.1:8b" does not support thinking', status=400)
    out, _, client = run([no_think, ollama_reply(FINISH)])
    assert client.requests[0]["think"] is True and "think" not in client.requests[1]
    assert out.status == "resolved" and out.usage["turns"] == 1


def test_server_down_ends_the_episode_with_an_error():
    out, _, _ = run([OllamaError("cannot reach Ollama at http://127.0.0.1:11434; start it with `ollama serve`")])
    assert out.status == "error" and "ollama serve" in out.summary


def test_turn_limit():
    out, _, client = run([ollama_reply(("get_batch", {"batch_id": "x"}))] * 3, max_turns=3)
    assert out.status == "budget_exhausted" and len(client.requests) == 3


def test_older_tool_results_are_trimmed_when_the_context_fills_up():
    script = [ollama_reply(("get_batch", {"batch_id": f"b{i}"}), prompt=1000 + 400 * i) for i in range(7)]
    out, _, client = run(script + [ollama_reply(FINISH)], num_ctx=4000)
    last = client.requests[-1]["messages"]
    results = [m["content"] for m in last if m["role"] == "tool"]
    assert results[:3] == [TRIMMED] * 3 and all(r != TRIMMED for r in results[-4:])
    assert out.status == "resolved" and any(t["type"] == "warning" for t in out.transcript)


def test_think_can_be_turned_off_and_options_pass_through():
    _, _, client = run([ollama_reply(FINISH)], think=None, options={"temperature": 0.3})
    assert "think" not in client.requests[0] and client.requests[0]["options"]["temperature"] == 0.3


# ---------------------------------------------------------------- readiness and engine choice
def test_ollama_status():
    cfg = OllamaSettings(model="qwen3.6:35b")
    assert ollama_status(cfg, FakeOllama())[0]
    assert ollama_status(OllamaSettings(model="qwen3"), FakeOllama(models=("qwen3:latest",)))[0]
    ok, why = ollama_status(cfg, FakeOllama(models=("llama3.2:1b",)))
    assert not ok and "ollama pull qwen3.6:35b" in why
    ok, why = ollama_status(cfg, FakeOllama(capabilities=("completion",)))
    assert not ok and "cannot call tools" in why
    down = FakeOllama()
    down._models = OllamaError("cannot reach Ollama at http://127.0.0.1:11434")
    assert ollama_status(cfg, down) == (False, "cannot reach Ollama at http://127.0.0.1:11434")


@pytest.mark.parametrize("host,url", [("127.0.0.1:11434", "http://127.0.0.1:11434"),
                                      ("0.0.0.0", "http://127.0.0.1:11434"),
                                      ("gpu-box:8080", "http://gpu-box:8080"),
                                      ("https://ollama.example.org", "https://ollama.example.org:443"),
                                      ("[::1]", "http://[::1]:11434"), ("[::1]:9000", "http://[::1]:9000")])
def test_ollama_host_parsing(host, url):
    assert ollama_url(host) == url


def resolver(tmp_path, client=None):
    o = object.__new__(Orchestrator)  # only the engine choice, without platforms
    o._client, o.settings = client, load_settings(config_path=tmp_path / "absent.yaml", home=tmp_path)
    return o


def test_auto_prefers_a_ready_local_model_and_never_picks_claude(tmp_path, monkeypatch):
    import blindfold.agents.ollama as mod

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-used")
    monkeypatch.setattr(mod, "ollama_status", lambda cfg, client=None: (True, "Ollama at test"))
    assert resolver(tmp_path)._resolve_mode("auto") == ("ollama", "Ollama at test")
    monkeypatch.setattr(mod, "ollama_status", lambda cfg, client=None: (False, "cannot reach Ollama"))
    assert resolver(tmp_path)._resolve_mode("auto") == ("heuristic", "auto: cannot reach Ollama")
    with pytest.raises(RuntimeError, match="cannot reach Ollama"):
        resolver(tmp_path)._resolve_mode("ollama")
    assert resolver(tmp_path)._resolve_mode("claude")[0] == "claude"  # only when asked for by name
