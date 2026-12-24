"""A stand-in for the Anthropic client: `client.beta.messages.stream(**params)` returns a context manager whose
`get_final_message()` yields the next scripted response. No network, no credentials."""

from __future__ import annotations

import copy
from types import SimpleNamespace as NS
from typing import Any, Callable


def usage(inp: int = 1200, out: int = 300, read: int = 0, write: int = 0) -> NS:
    return NS(input_tokens=inp, output_tokens=out, cache_read_input_tokens=read, cache_creation_input_tokens=write)


def message(*blocks: Any, stop: str = "tool_use", use: NS | None = None, category: str | None = None) -> NS:
    return NS(content=list(blocks), stop_reason=stop, usage=use or usage(), model="claude-opus-5-5",
              stop_details=NS(category=category) if category else None)


def tool(name: str, input: dict[str, Any], id: str | None = None) -> NS:
    tool.n = getattr(tool, "n", 0) + 1
    return NS(type="tool_use", name=name, input=input, id=id or f"toolu_{tool.n:04d}")


def text(t: str) -> NS:
    return NS(type="text", text=t)


def thinking(t: str) -> NS:
    return NS(type="thinking", thinking=t)


class _Stream:
    def __init__(self, result: Any):
        self.result = result

    def __enter__(self) -> "_Stream":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def get_final_message(self) -> Any:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeClient:
    """`script` items are responses, exceptions, or callables taking the request's messages."""

    def __init__(self, script: list[Any] | Callable[[list[dict[str, Any]]], Any]):
        self.script = script
        self.requests: list[dict[str, Any]] = []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **params: Any) -> _Stream:
        snapshot = dict(params, messages=copy.copy(params["messages"]))
        self.requests.append(snapshot)
        if callable(self.script):
            return _Stream(self.script(snapshot["messages"]))
        if not self.script:
            raise AssertionError("the agent made more requests than the script has responses")
        item = self.script.pop(0)
        return _Stream(item(snapshot["messages"]) if callable(item) else item)


class StubRegistry:
    """Stands in for the operation registry in loop tests: three operations, one of which always fails."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def tools_for(self, role: str, eager_input_streaming: bool = True) -> list[dict]:
        tools = [{"name": n, "description": f"{n} operation", "input_schema": {"type": "object"}}
                 for n in ("finish_episode", "get_batch", "update_contract")]
        if eager_input_streaming:
            for t in tools:
                t["eager_input_streaming"] = True
        return tools

    def call(self, ctx, name: str, args: Any):
        from blindfold.ops.registry import OpResult

        self.calls.append((name, args))
        ctx.calls += 1
        if not isinstance(args, dict):
            return OpResult({"error": "input must be a JSON object"}, is_error=True, status="error")
        if name == "finish_episode":
            ctx.finished = {"outcome": args["outcome"], "summary": args["summary"]}
            return OpResult({"ok": True})
        if name == "update_contract":
            return OpResult({"error": "no dry run of this change in this episode"}, is_error=True, status="error")
        return OpResult({"batch_id": args.get("batch_id"), "status": "held_schema"})


def stub_ctx(role: str = "schema_steward") -> NS:
    return NS(role=role, episode_id=1, calls=0, finished=None, control=NS(update_episode=lambda *a, **k: None))


# ---------------------------------------------------------------- Ollama
def ollama_reply(*calls: tuple[str, Any], content: str = "", thinking: str = "", done: str = "stop",
                 prompt: int = 1500, cached: int = 0, out: int = 120) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if thinking:
        msg["thinking"] = thinking
    if calls:
        msg["tool_calls"] = [{"id": f"call_{i}", "function": {"index": i, "name": n, "arguments": a}}
                             for i, (n, a) in enumerate(calls)]
    return {"model": "qwen3.6:35b", "done": True, "done_reason": done, "prompt_eval_count": prompt,
            "prompt_eval_cached_count": cached, "eval_count": out, "message": msg}


class FakeOllama:
    """Stands in for OllamaClient: scripted chat replies (dicts, exceptions or callables), a model list, capabilities."""

    def __init__(self, script: list[Any] | Callable[[list[dict[str, Any]]], Any] = (),
                 models: tuple[str, ...] = ("qwen3.6:35b",), capabilities: tuple[str, ...] = ("completion", "tools")):
        self.script = script if callable(script) else list(script)
        self.requests: list[dict[str, Any]] = []
        self._models, self._caps = list(models), list(capabilities)

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(dict(payload, messages=copy.deepcopy(payload["messages"])))
        item = self.script(payload["messages"]) if callable(self.script) else self.script.pop(0)
        if callable(item):
            item = item(payload["messages"])
        if isinstance(item, Exception):
            raise item
        return item

    def models(self) -> list[str]:
        if isinstance(self._models, Exception):
            raise self._models
        return list(self._models)

    def show(self, model: str) -> dict[str, Any]:
        return {"capabilities": list(self._caps)}
