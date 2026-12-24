"""A free, local engine: an open-weight model served by Ollama drives the same tool loop as Claude.

Nothing leaves the machine. The model runs in Ollama on localhost and, like every engine, sees only what the
operation registry returns (metadata, never rows), through the same role checks, dry-run evidence rule, policy,
guard and audit log. It talks to Ollama's native ``/api/chat`` endpoint with the operation catalog as function
tools, so any model with tool calling works: ``ollama list`` shows what you have, ``ollama show <model>`` its
capabilities.

The client uses only the standard library (no extra dependency).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from ..config import AgentSettings, OllamaSettings
from ..ops import OpContext, Registry
from ..util import now_iso
from .base import EpisodeOutcome
from .prompts import event_message, system_prompt

NUDGE = ("You ended your turn without calling finish_episode. If you are done, call finish_episode with the "
         "outcome and a summary; otherwise continue with the next operation.")
BAD_CALL = ("Your last reply contained a tool call that could not be parsed ({error}). Nothing was run. Make the "
            "call again, one operation per tool call, with arguments that match the operation's schema.")
# Each model family has its own tool-call syntax and Ollama its own parser for it, so a malformed call surfaces as an
# HTTP 500 with a parser-specific message ("qwen3.5 tool call parsing failed", "invalid tool call: ...",
# "expected element type <function> but have <parameter>", ...). These words mark one; other 5xx are retried as is.
MALFORMED_HINTS = ("tool call", "pars", "expected element", "argument", "function", "unterminated", "invalid")
MAX_RETRIES = 2  # failed generations in a row that are retried before the episode gives up
TRIMMED = ("[older result trimmed to keep the context window small; call the operation again if you still need "
           "it]")
KEEP_RECENT_RESULTS = 4  # tool results kept verbatim when older ones are trimmed


class OllamaError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class OllamaClient:
    """Just enough of Ollama's REST API: chat, list models, show a model."""

    def __init__(self, url: str, timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _call(self, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if data is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            try:
                detail = json.loads(body).get("error", body)
            except ValueError:
                detail = body
            raise OllamaError(f"Ollama {path} returned HTTP {exc.code}: {detail}", status=exc.code) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            raise OllamaError(f"cannot reach Ollama at {self.url} ({reason}); start it with `ollama serve` "
                              "or the Ollama app") from None

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._call("/api/chat", payload)

    def models(self) -> list[str]:
        return [m["name"] for m in self._call("/api/tags", timeout=5).get("models", [])]

    def show(self, model: str) -> dict[str, Any]:
        return self._call("/api/show", {"model": model}, timeout=10)


def ollama_status(cfg: OllamaSettings, client: Any = None) -> tuple[bool, str]:
    """Is Ollama reachable, is the configured model pulled, and can it call tools?"""
    client = client or OllamaClient(cfg.url, timeout=10)
    try:
        names = client.models()
    except OllamaError as exc:
        return False, str(exc)
    if cfg.model not in names and f"{cfg.model}:latest" not in names:
        have = ", ".join(sorted(names)) or "none"
        return False, f"model {cfg.model!r} is not pulled (have: {have}); run `ollama pull {cfg.model}`"
    try:
        caps = client.show(cfg.model).get("capabilities") or []
    except OllamaError as exc:
        return False, str(exc)
    if caps and "tools" not in caps:
        return False, f"model {cfg.model!r} cannot call tools (capabilities: {', '.join(caps)})"
    return True, f"Ollama at {cfg.url}"


class OllamaAgent:
    engine = "ollama"

    def __init__(self, registry: Registry, settings: AgentSettings, cfg: OllamaSettings, client: Any = None):
        self.registry = registry
        self.settings = settings
        self.cfg = cfg
        self.model = cfg.model
        self.think = cfg.think  # dropped for good if the model turns out to have no thinking mode
        self.client = client or OllamaClient(cfg.url, cfg.timeout_s)

    # ------------------------------------------------------------------ the loop
    def run(self, ctx: OpContext, event: dict[str, Any], context: dict[str, Any]) -> EpisodeOutcome:
        s, cfg = self.settings, self.cfg
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}}
                 for t in self.registry.tools_for(ctx.role, eager_input_streaming=False)]
        opening = event_message(event, context)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt(ctx.role)},
                                          {"role": "user", "content": opening}]
        transcript: list[dict[str, Any]] = [{"type": "event", "text": opening, "ts": now_iso()}]
        usage = {"turns": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
                 "cache_write_tokens": 0, "cost_usd": 0.0}
        nudged = False
        retries = 0

        def end(status: str, summary: str) -> EpisodeOutcome:
            transcript.append({"type": "end", "status": status, "text": summary, "ts": now_iso()})
            return EpisodeOutcome(status, summary, transcript, dict(usage))

        while usage["turns"] < s.max_turns:
            started = time.monotonic()
            try:
                resp = self.client.chat(self._payload(messages, tools))
            except OllamaError as exc:
                # A model with tool calling but no thinking mode (e.g. llama3.1): carry on without thinking.
                if exc.status == 400 and "think" in str(exc).lower() and self.think not in (None, False):
                    self.think = None
                    transcript.append({"type": "warning", "text": f"{self.model} has no thinking mode; "
                                                                  "continuing without it", "ts": now_iso()})
                    continue
                # A failed generation (usually a malformed tool call, sometimes a runner restart): nothing ran.
                if exc.status is not None and exc.status >= 500 and retries < MAX_RETRIES:
                    retries += 1
                    detail = str(exc).split(": ", 1)[-1][:300]
                    malformed = any(h in detail.lower() for h in MALFORMED_HINTS)
                    transcript.append({"type": "warning", "ts": now_iso(), "text": (
                        f"{'malformed tool call' if malformed else 'Ollama error'} ({detail}); trying again "
                        f"({retries}/{MAX_RETRIES})")})
                    if malformed:
                        messages.append({"role": "user", "content": BAD_CALL.format(error=detail)})
                    continue
                # Unreachable server, missing model, or failures that keep coming: the episode ends here, with
                # its transcript, and the orchestrator opens an incident for a human.
                return end("error", str(exc))
            retries = 0
            usage["turns"] += 1
            # prompt_eval_count is the whole prompt; prompt_eval_cached_count the part reused from the KV cache.
            prompt, cached = int(resp.get("prompt_eval_count") or 0), int(resp.get("prompt_eval_cached_count") or 0)
            usage["input_tokens"] += max(prompt - cached, 0)
            usage["cache_read_tokens"] += cached
            usage["output_tokens"] += int(resp.get("eval_count") or 0)
            msg = resp.get("message") or {}
            content = (msg.get("content") or "").strip()
            calls = msg.get("tool_calls") or []
            self._record(transcript, msg, resp, time.monotonic() - started)
            ctx.control.update_episode(ctx.episode_id, turns=usage["turns"], tool_calls=ctx.calls,
                                       input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                                       cache_read_tokens=usage["cache_read_tokens"], transcript=transcript)

            if resp.get("done_reason") == "length":
                # A response cut off mid-way may hold a half-written tool call: never run it.
                return end("error", f"the response hit the {cfg.num_predict}-token limit before it was complete")
            assistant: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                assistant["tool_calls"] = calls
            messages.append(assistant)
            if not calls:
                if nudged:
                    return end("failed", content[:1500] or "the agent stopped without calling finish_episode")
                nudged = True
                messages.append({"role": "user", "content": NUDGE})
                continue

            for call in calls:
                fn = call.get("function") or {}
                name, args = fn.get("name") or "?", fn.get("arguments")
                if isinstance(args, str):  # some models/templates return the arguments as a JSON string
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        pass  # the registry answers "input must be a JSON object" (and audits it)
                t0 = time.monotonic()
                res = self.registry.call(ctx, name, args)
                text = res.text()
                messages.append({"role": "tool", "tool_name": name, "content": text})
                transcript.append({"type": "tool_result", "name": name, "status": res.status,
                                   "ms": int((time.monotonic() - t0) * 1000),
                                   "content": text if len(text) <= 6000 else text[:6000] + " ..."})
            if ctx.finished:
                return end(ctx.finished["outcome"], ctx.finished["summary"])
            self._fit_context(messages, resp, transcript)
        return end("budget_exhausted", f"no finish_episode after {s.max_turns} turns")

    # ------------------------------------------------------------------ helpers
    def _payload(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        cfg = self.cfg
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages, "tools": tools, "stream": False,
            "keep_alive": cfg.keep_alive,
            "options": {"num_ctx": cfg.num_ctx, "num_predict": cfg.num_predict, **(cfg.options or {})},
        }
        if self.think is not None:
            payload["think"] = self.think
        return payload

    def _fit_context(self, messages: list[dict[str, Any]], resp: dict[str, Any],
                     transcript: list[dict[str, Any]]) -> None:
        """Local context windows are small: when the prompt passes 75% of num_ctx, trim older tool results."""
        used = int(resp.get("prompt_eval_count") or 0) + int(resp.get("eval_count") or 0)
        if used < 0.75 * self.cfg.num_ctx:
            return
        results = [i for i, m in enumerate(messages) if m["role"] == "tool" and m["content"] != TRIMMED]
        old = results[:-KEEP_RECENT_RESULTS]
        for i in old:
            messages[i] = dict(messages[i], content=TRIMMED)
        if old:
            transcript.append({"type": "warning", "text": f"context {used}/{self.cfg.num_ctx} tokens: trimmed "
                                                          f"{len(old)} older tool result(s)", "ts": now_iso()})

    def _record(self, transcript: list[dict[str, Any]], msg: dict[str, Any], resp: dict[str, Any],
                seconds: float) -> None:
        ts = now_iso()
        if (msg.get("thinking") or "").strip():
            transcript.append({"type": "thinking", "text": msg["thinking"].strip(), "ts": ts})
        if (msg.get("content") or "").strip():
            transcript.append({"type": "text", "text": msg["content"].strip(), "ts": ts})
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            transcript.append({"type": "tool_use", "name": fn.get("name"), "input": fn.get("arguments"), "ts": ts})
        transcript.append({"type": "meta", "model": resp.get("model") or self.model,
                           "stop_reason": resp.get("done_reason"), "seconds": round(seconds, 1),
                           "prompt_tokens": resp.get("prompt_eval_count"), "output_tokens": resp.get("eval_count"),
                           "ts": ts})
