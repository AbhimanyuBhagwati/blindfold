"""What every agent engine returns, and how the orchestrator picks an engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..ops import OpContext


@dataclass
class EpisodeOutcome:
    # resolved | escalated | no_action  (the agent finished)
    # failed | refused | budget_exhausted | error  (it did not)
    status: str
    summary: str
    transcript: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, float] = field(default_factory=dict)


class Agent(Protocol):
    engine: str
    model: str | None

    def run(self, ctx: OpContext, event: dict[str, Any], context: dict[str, Any]) -> EpisodeOutcome: ...


def claude_credentials() -> tuple[bool, str]:
    """Can the Anthropic SDK authenticate without arguments? (API key, auth token, or an `ant auth login` profile)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return True, "ANTHROPIC_API_KEY"
    try:
        from anthropic.lib.credentials._chain import default_credentials  # resolved the way the client does
    except ImportError:
        return bool(os.environ.get("ANTHROPIC_AUTH_TOKEN")), "ANTHROPIC_AUTH_TOKEN"
    try:
        found = default_credentials()
    except Exception as exc:  # noqa: BLE001 - a broken profile means "not available", with the reason
        return False, f"credential profile error: {exc}"
    return (found is not None), ("profile" if found is not None else "no credentials found")
