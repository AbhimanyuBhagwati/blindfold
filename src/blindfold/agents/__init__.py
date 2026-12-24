"""Agent engines: a local open-weight model via Ollama (free), Claude (Messages API), and an offline
heuristic baseline. All three act only through the operation registry."""

from .base import Agent, EpisodeOutcome, claude_credentials
from .heuristic import HeuristicAgent

__all__ = ["Agent", "EpisodeOutcome", "HeuristicAgent", "claude_credentials"]
