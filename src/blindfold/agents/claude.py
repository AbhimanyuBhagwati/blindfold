"""The Claude agent: a manual tool-use loop over the operation catalog.

One episode per event. The role's system prompt and tool list are frozen (and
sorted), so after the first request of an episode they are served from the
prompt cache. Every tool call goes through the registry, i.e. through role
checks, schema validation, the evidence rule, the policy engine, the guard and
the audit log; the model never touches the platform directly.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ..config import AgentSettings
from ..ops import OpContext, Registry
from ..util import now_iso
from .base import EpisodeOutcome
from .prompts import event_message, system_prompt

# USD per million tokens: input, output, cache read, cache write (5 minute TTL).
PRICING = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
NUDGE = ("You ended your turn without calling finish_episode. If you are done, call finish_episode with the "
         "outcome and a summary; otherwise continue with the next operation.")


class Usage:
    def __init__(self, model: str):
        self.model = model
        self.input = self.output = self.cache_read = self.cache_write = 0
        self.turns = 0

    def add(self, usage: Any) -> None:
        self.turns += 1
        self.input += getattr(usage, "input_tokens", 0) or 0
        self.output += getattr(usage, "output_tokens", 0) or 0
        self.cache_read += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.cache_write += getattr(usage, "cache_creation_input_tokens", 0) or 0

    @property
    def cost(self) -> float:
        p_in, p_out, p_read, p_write = PRICING.get(self.model, PRICING["claude-opus-5-5"])
        return (self.input * p_in + self.output * p_out + self.cache_read * p_read + self.cache_write * p_write) / 1e6

    def as_dict(self) -> dict[str, float]:
        return {"turns": self.turns, "input_tokens": self.input, "output_tokens": self.output,
                "cache_read_tokens": self.cache_read, "cache_write_tokens": self.cache_write,
                "cost_usd": round(self.cost, 4)}


class ClaudeAgent:
    engine = "claude"

    def __init__(self, registry: Registry, settings: AgentSettings, client: Any = None):
        self.registry = registry
        self.settings = settings
        self.model = settings.model
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    # ------------------------------------------------------------------ the loop
    def run(self, ctx: OpContext, event: dict[str, Any], context: dict[str, Any]) -> EpisodeOutcome:
        s = self.settings
        system = [{"type": "text", "text": system_prompt(ctx.role), "cache_control": {"type": "ephemeral"}}]
        tools = self.registry.tools_for(ctx.role)
        opening = event_message(event, context)
        messages: list[dict[str, Any]] = [{"role": "user", "content": opening}]
        transcript: list[dict[str, Any]] = [{"type": "event", "text": opening, "ts": now_iso()}]
        usage = Usage(self.model)
        nudged = False
        bad_json = 0

        def end(status: str, summary: str) -> EpisodeOutcome:
            transcript.append({"type": "end", "status": status, "text": summary, "ts": now_iso()})
            return EpisodeOutcome(status, summary, transcript, usage.as_dict())

        while usage.turns < s.max_turns:
            try:
                response = self._request(system, tools, messages)
                bad_json = 0
            except ValueError as exc:
                # Streamed tool input the SDK could not parse at all: no complete tool_use block exists,
                # so there is nothing to answer; re-issue the turn (bounded).
                bad_json += 1
                transcript.append({"type": "warning", "text": f"unparseable tool input, retrying: {exc}"})
                if bad_json > 2:
                    return end("error", f"model produced unparseable tool input three times: {exc}")
                continue
            usage.add(response.usage)
            messages.append({"role": "assistant", "content": response.content})
            self._record(transcript, response)
            ctx.control.update_episode(ctx.episode_id, turns=usage.turns, tool_calls=ctx.calls,
                                       input_tokens=usage.input, output_tokens=usage.output,
                                       cache_read_tokens=usage.cache_read, cache_write_tokens=usage.cache_write,
                                       cost_usd=round(usage.cost, 4), transcript=transcript)

            if response.stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                category = getattr(details, "category", None) if details else None
                return end("refused", f"the model declined to continue (category: {category or 'unspecified'})")
            if response.stop_reason == "pause_turn":
                continue
            tool_uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            if response.stop_reason == "max_tokens":
                # A truncated tool input still parses as a (partial) object: never run it.
                return end("error", "the response hit max_tokens before it was complete")
            if usage.cost > s.max_episode_cost_usd:
                return end("budget_exhausted", f"episode cost ${usage.cost:.2f} exceeded the "
                                               f"${s.max_episode_cost_usd:.2f} budget")
            if not tool_uses:
                if nudged:
                    text = " ".join(getattr(b, "text", "") for b in response.content
                                    if getattr(b, "type", None) == "text").strip()
                    return end("failed", text[:1500] or "the agent stopped without calling finish_episode")
                nudged = True
                messages.append({"role": "user", "content": NUDGE})
                continue

            results = []
            for block in tool_uses:
                started = time.monotonic()
                res = self.registry.call(ctx, block.name, block.input)
                content = res.text()
                item: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id, "content": content}
                if res.is_error:
                    item["is_error"] = True
                results.append(item)
                transcript.append({"type": "tool_result", "name": block.name, "status": res.status,
                                   "ms": int((time.monotonic() - started) * 1000),
                                   "content": content if len(content) <= 6000 else content[:6000] + " ..."})
            if ctx.finished:
                return end(ctx.finished["outcome"], ctx.finished["summary"])
            messages.append({"role": "user", "content": results})
        return end("budget_exhausted", f"no finish_episode after {s.max_turns} turns")

    # ------------------------------------------------------------------ API call
    def _request(self, system: list[dict[str, Any]], tools: list[dict[str, Any]],
                 messages: list[dict[str, Any]]) -> Any:
        s = self.settings
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": s.max_tokens,
            "system": system,
            "tools": tools,
            "messages": messages,
            "thinking": {"type": "adaptive", "display": s.thinking_display},
            "output_config": {"effort": s.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if s.refusal_fallback:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        with self.client.beta.messages.stream(**params) as stream:
            return stream.get_final_message()

    # ------------------------------------------------------------------ transcript
    @staticmethod
    def _record(transcript: list[dict[str, Any]], response: Any) -> None:
        ts = now_iso()
        for block in response.content:
            kind = getattr(block, "type", None)
            if kind == "thinking" and getattr(block, "thinking", ""):
                transcript.append({"type": "thinking", "text": block.thinking, "ts": ts})
            elif kind == "text" and getattr(block, "text", "").strip():
                transcript.append({"type": "text", "text": block.text, "ts": ts})
            elif kind == "tool_use":
                transcript.append({"type": "tool_use", "name": block.name,
                                   "input": json.loads(json.dumps(block.input, default=str)), "ts": ts})
            elif kind == "fallback":
                src = getattr(getattr(block, "from_", None), "model", "?")
                dst = getattr(getattr(block, "to", None), "model", "?")
                transcript.append({"type": "fallback", "text": f"{src} declined; {dst} continued", "ts": ts})
        if getattr(response, "model", None):
            transcript.append({"type": "meta", "model": response.model, "stop_reason": response.stop_reason, "ts": ts})
