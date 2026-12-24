"""The operation registry: the only way anything acts on the platform.

Every call, whether from the Claude agent, the offline heuristic agent or a
human on the CLI, goes through ``Registry.call``:

    role check -> budget -> JSON-schema validation -> prepare (compute the change)
    -> evidence check (spec changes must have been dry-run in this episode)
    -> policy (allow | park as approval | deny) -> handler -> guard -> audit

Agents therefore cannot see rows (handlers only return metadata and the guard
redacts anything that slips through), cannot change anything without a
reason, and cannot loosen a guarantee without a human.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import jsonschema

from ..guard import guard
from ..policy import Decision, Policy
from ..specs import SpecError
from ..transforms import RuleError

log = logging.getLogger("blindfold.ops")


class OpError(Exception):
    """An expected failure; the message is returned to the caller as the tool result."""


@dataclass
class Op:
    name: str
    description: str
    params: dict[str, Any]
    handler: Callable[..., Any]
    required: tuple[str, ...] = ()
    prepare: Callable[..., dict[str, Any]] | None = None
    mutating: bool = False
    risk: str = "low"
    evidence: str | None = None  # "contract" | "transform": proposed body must have been dry-run
    terminal: bool = False

    @property
    def input_schema(self) -> dict[str, Any]:
        props = dict(self.params)
        required = list(self.required)
        if self.mutating:
            props["reason"] = {"type": "string", "minLength": 8, "maxLength": 600,
                               "description": "Why you are doing this, with the evidence. Written to the audit log."}
            required.append("reason")
        return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


@dataclass
class Budget:
    max_tool_calls: int = 30
    max_mutations: int = 12


@dataclass
class OpContext:
    pipeline: Any
    actor: str
    role: str
    episode_id: int | None = None
    event: dict[str, Any] | None = None
    budget: Budget = field(default_factory=Budget)
    approval_id: int | None = None
    expected_base: int | None = None  # spec version an approved change was proposed against
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: int = 0
    mutations: int = 0
    finished: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def control(self):
        return self.pipeline.control

    @property
    def event_id(self) -> int | None:
        return self.event["id"] if self.event else None


@dataclass
class OpResult:
    content: Any
    is_error: bool = False
    status: str = "ok"  # ok | error | denied | pending_approval

    def text(self) -> str:
        return json.dumps(self.content, default=str, ensure_ascii=False)


class Registry:
    def __init__(self, policy: Policy):
        self.policy = policy
        self.ops: dict[str, Op] = {}

    def register(self, op: Op) -> Op:
        if op.name in self.ops:
            raise ValueError(f"duplicate op {op.name}")
        self.ops[op.name] = op
        return op

    def names_for(self, role: str) -> list[str]:
        return [n for n in sorted(self.ops) if self.policy.role_allows(role, n)]

    def tools_for(self, role: str, eager_input_streaming: bool = True) -> list[dict[str, Any]]:
        """Claude tool definitions for a role, in a deterministic order (keeps the prompt cache stable)."""
        tools = []
        for name in self.names_for(role):
            op = self.ops[name]
            tool = {"name": name, "description": op.description, "input_schema": op.input_schema}
            if eager_input_streaming:
                tool["eager_input_streaming"] = True
            tools.append(tool)
        return tools

    # ------------------------------------------------------------------ calling
    def call(self, ctx: OpContext, name: str, args: Any) -> OpResult:
        started = time.monotonic()
        op = self.ops.get(name)
        if op is None:
            return self._finish(ctx, name, args, None, started, error=f"unknown operation {name!r}")
        if not self.policy.role_allows(ctx.role, name):
            return self._finish(ctx, name, args, op, started, status="denied",
                                error=f"operation {name} is not available to the {ctx.role} role")
        ctx.calls += 1
        if ctx.calls > ctx.budget.max_tool_calls and not op.terminal:
            return self._finish(ctx, name, args, op, started,
                                error=f"tool-call budget of {ctx.budget.max_tool_calls} is used up; call finish_episode")
        if not isinstance(args, dict):
            return self._finish(ctx, name, args, op, started, error="input must be a JSON object")
        try:
            jsonschema.validate(args, op.input_schema)
        except jsonschema.ValidationError as exc:
            where = "/".join(str(p) for p in exc.absolute_path) or "input"
            return self._finish(ctx, name, args, op, started, error=f"invalid input at {where}: {exc.message}")
        if op.mutating and ctx.mutations >= ctx.budget.max_mutations:
            return self._finish(ctx, name, args, op, started,
                                error=f"mutation budget of {ctx.budget.max_mutations} is used up; call finish_episode")

        try:
            plan = op.prepare(ctx, args) if op.prepare else None
        except (OpError, SpecError, RuleError, ValueError, KeyError) as exc:
            return self._finish(ctx, name, args, op, started, error=_msg(exc))

        if ctx.expected_base is not None and plan and plan.get("base_version") != ctx.expected_base:
            return self._finish(ctx, name, args, op, started, error=(
                f"stale approval: {plan.get('kind')} for {plan.get('entity')} is at version {plan.get('base_version')}, "
                f"the request was made against version {ctx.expected_base}; it must be proposed again"))

        evidence = None
        if op.evidence and plan and ctx.role != "operator" and ctx.approval_id is None:
            evidence = ctx.evidence.get(f"{plan['entity']}:{op.evidence}:{plan['hash']}")
            if evidence is None:
                return self._finish(ctx, name, args, op, started, error=(
                    f"{name}: this exact change has not been dry-run in this episode. Call dry_run_batch with the "
                    f"same change sets against the affected batch, read the outcome, then apply exactly those changes."))

        if ctx.approval_id is not None:
            decision = Decision("allow", op.risk, [f"approved by a human (approval #{ctx.approval_id})"])
        else:
            decision = self.policy.evaluate(name, op.risk, args, ctx.role, plan)

        if decision.action == "deny":
            return self._finish(ctx, name, args, op, started, status="denied", decision=decision,
                                error="denied by policy: " + "; ".join(decision.reasons))

        if decision.action == "approve":
            entity = (plan or {}).get("entity") or args.get("entity")
            if entity is None and args.get("batch_id"):
                batch = ctx.control.get_batch(args["batch_id"])
                entity = batch["entity"] if batch else None
            stored = {"args": args, "base_version": plan.get("base_version") if plan else None,
                      "entity": entity,
                      "batch_id": args.get("batch_id"), "evidence": evidence,
                      "change_summary": (plan or {}).get("summary")}
            approval_id = ctx.control.create_approval(
                episode_id=ctx.episode_id, actor=ctx.actor, op=name, params=stored, reason=args.get("reason"),
                why_gated="; ".join(decision.reasons))
            content = {"status": "pending_approval", "approval_id": approval_id, "why": decision.reasons,
                       "note": "Nothing has been changed yet. A human must approve this request; the orchestrator "
                               "applies it (and re-runs held batches) once approved. Do not try to work around it."}
            return self._finish(ctx, name, args, op, started, status="pending_approval", decision=decision,
                                content=content)

        if op.mutating:
            ctx.mutations += 1
        try:
            result = op.handler(ctx, args, plan)
        except (OpError, SpecError, RuleError, ValueError, KeyError) as exc:
            return self._finish(ctx, name, args, op, started, decision=decision, error=_msg(exc))
        except Exception as exc:  # noqa: BLE001 - report, never crash the agent loop
            log.exception("operation %s failed", name)
            return self._finish(ctx, name, args, op, started, decision=decision,
                                error=f"internal error in {name}: {type(exc).__name__}: {_msg(exc)}")
        return self._finish(ctx, name, args, op, started, decision=decision, content=result)

    def execute_approval(self, pipeline: Any, approval: dict[str, Any]) -> OpResult:
        stored = approval["params"]
        ctx = OpContext(pipeline=pipeline, actor=f"{approval['actor']} (approval #{approval['id']} by "
                                                 f"{approval.get('decided_by') or 'human'})",
                        role="operator", episode_id=approval.get("episode_id"), approval_id=approval["id"],
                        expected_base=stored.get("base_version"))
        return self.call(ctx, approval["op"], stored["args"])

    # ------------------------------------------------------------------ bookkeeping
    def _finish(self, ctx: OpContext, name: str, args: Any, op: Op | None, started: float, *,
                status: str | None = None, decision: Decision | None = None, content: Any = None,
                error: str | None = None) -> OpResult:
        duration = int((time.monotonic() - started) * 1000)
        if error is not None:
            status = status or "error"
            safe, _ = guard({"error": error, **({"policy": decision.reasons} if decision and status == "denied"
                                                else {})})
            result = OpResult(safe, is_error=True, status=status)
        else:
            safe, redacted = guard(content)
            if redacted and isinstance(safe, dict):
                safe["_guard"] = f"{redacted} value(s) redacted"
            result = OpResult(safe, status=status or "ok")
        text = result.text()
        stored = result.content if len(text) <= 4000 else {"preview": text[:2000], "truncated": True}
        risk = decision.risk if decision else (op.risk if op else "low")
        ctx.control.audit(episode_id=ctx.episode_id, actor=ctx.actor, op=name,
                          params=args if isinstance(args, dict) else {"raw": str(args)[:500]},
                          risk=risk, decision=status or "ok",
                          reason=(args.get("reason") if isinstance(args, dict) else None) or
                                 ("; ".join(decision.reasons) if decision and decision.reasons and op and op.mutating
                                  else None),
                          result=None if result.is_error else stored, error=error, duration_ms=duration)
        ctx.trace.append({"op": name, "args": args, "status": result.status, "is_error": result.is_error,
                          "result": result.content})
        return result


def _msg(exc: Exception) -> str:
    text = str(exc)
    if isinstance(exc, KeyError) and text.startswith(("'", '"')):
        text = text[1:-1]
    return text.splitlines()[0] if text else type(exc).__name__
