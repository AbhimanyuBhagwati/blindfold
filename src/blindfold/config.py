"""Settings: where local state lives, which model runs the agents, routing and policy knobs.

Values come from ``blindfold.yaml`` in the working directory (or the file named by
``BLINDFOLD_CONFIG``); ``BLINDFOLD_HOME`` moves the runtime data directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

# Which handler deals with each event type. "playbook:*" handlers are deterministic
# pipeline code; "agent:*" handlers start an agent episode with that role.
DEFAULT_ROUTES: dict[str, str] = {
    "source.changed": "playbook:ingest",
    "file.landed": "playbook:ingest",
    "silver.updated": "playbook:publish",
    "schema.drift": "agent:schema_steward",
    "quality.failed": "agent:quality_steward",
    "anomaly.detected": "agent:quality_steward",
    "publish.failed": "agent:sentinel",
    "freshness.breached": "agent:sentinel",
    "freshness.recovered": "playbook:recovered",
    "pipeline.error": "agent:sentinel",
}


@dataclass
class AgentSettings:
    # auto: a local Ollama model when one is running and pulled, else the offline heuristic engine.
    # Paid engines are never picked implicitly: Claude runs only when mode is "claude".
    mode: str = "auto"  # auto | ollama | claude | heuristic
    model: str = "claude-opus-5-5"
    effort: str = "medium"  # low | medium | high | xhigh | max
    max_tokens: int = 16000
    max_turns: int = 16
    max_tool_calls: int = 30
    max_episode_cost_usd: float = 2.0
    refusal_fallback: bool = True
    thinking_display: str = "summarized"  # summarized | omitted


@dataclass
class AnomalySettings:
    min_baseline: int = 3  # published batches needed before anomaly checks start
    window: int = 6  # how many recent batches form the baseline
    volume_low: float = 0.3  # batch rows < 30% of baseline median -> volume drop
    volume_high: float = 4.0  # batch rows > 4x baseline median -> volume spike
    mean_ratio: float = 8.0  # mean moves by more than 8x (or below 1/8) -> mean shift
    null_jump: float = 0.25  # null rate rises by more than 25 points -> null spike


@dataclass
class OllamaSettings:
    """A free, local engine: any open-weight model with tool calling, served by Ollama."""

    url: str = "http://127.0.0.1:11434"  # OLLAMA_HOST overrides
    model: str = "qwen3.6:35b"  # BLINDFOLD_OLLAMA_MODEL or `--model` override
    think: bool | str | None = True  # True / False, or "low" | "medium" | "high" for models with levels
    num_ctx: int = 32768  # context window per request; older tool results are trimmed when it fills up
    num_predict: int = 8192  # cap per response, so a runaway generation ends
    keep_alive: str = "30m"  # keep the model loaded between episodes
    timeout_s: float = 600.0
    options: dict[str, Any] = field(default_factory=dict)  # extra Ollama options, e.g. {"temperature": 0.6}


@dataclass
class PolicySettings:
    # Operations that always wait for a human decision.
    require_approval: list[str] = field(default_factory=lambda: ["rollback_dataset"])
    # A batch may not be published while more than this share of its rows is quarantined.
    max_quarantine_rate: float = 0.2


@dataclass
class Settings:
    root: Path
    home: Path
    pg_port: int = 55432
    pg_dsn: str | None = None  # use an external Postgres instead of the private cluster
    agent: AgentSettings = field(default_factory=AgentSettings)
    ollama: OllamaSettings = field(default_factory=OllamaSettings)
    anomaly: AnomalySettings = field(default_factory=AnomalySettings)
    policy: PolicySettings = field(default_factory=PolicySettings)
    routes: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_ROUTES))

    # ---- runtime paths -------------------------------------------------
    @property
    def control_db(self) -> Path:
        return self.home / "control.db"

    @property
    def lakehouse_dir(self) -> Path:
        return self.home / "lakehouse"

    @property
    def snowflake_dir(self) -> Path:
        return self.home / "snowflake"

    @property
    def landing_dir(self) -> Path:
        return self.home / "landing"

    @property
    def staging_dir(self) -> Path:
        return self.home / "staging"

    @property
    def pg_data_dir(self) -> Path:
        return self.home / "postgres"

    @property
    def pg_log(self) -> Path:
        return self.home / "postgres.log"

    def ensure_dirs(self) -> None:
        for p in (self.home, self.lakehouse_dir, self.snowflake_dir, self.landing_dir, self.staging_dir):
            p.mkdir(parents=True, exist_ok=True)


def _merge_dataclass(obj: Any, values: dict[str, Any] | None) -> Any:
    if not values:
        return obj
    known = {f.name for f in fields(obj)}
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"unknown setting {type(obj).__name__}.{key}")
        setattr(obj, key, value)
    return obj


def ollama_url(host: str) -> str:
    """OLLAMA_HOST may be "host:port", "0.0.0.0:11434" or a full URL; return a URL a client can call."""
    host = host.strip()
    explicit = "://" in host
    if not explicit:
        host = "http://" + host
    scheme, _, rest = host.partition("://")
    netloc, _, path = rest.partition("/")
    if ":" not in netloc or netloc.endswith("]"):  # no port (a bracketed IPv6 address has colons of its own)
        name, port = netloc, ""
    else:
        name, _, port = netloc.rpartition(":")
    if name in ("", "0.0.0.0", "[::]"):
        name = "127.0.0.1"
    if not port:  # same defaults as Ollama: a bare host means 11434, an explicit scheme its standard port
        port = {"http": "80", "https": "443"}.get(scheme, "11434") if explicit else "11434"
    return f"{scheme}://{name}:{port}" + (f"/{path}" if path else "")


def load_settings(config_path: str | os.PathLike | None = None, home: str | os.PathLike | None = None) -> Settings:
    root = Path.cwd()
    path = Path(config_path or os.environ.get("BLINDFOLD_CONFIG", root / "blindfold.yaml"))
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
        root = path.resolve().parent
    home_dir = Path(home or os.environ.get("BLINDFOLD_HOME") or raw.get("home") or root / ".blindfold")
    if not home_dir.is_absolute():
        home_dir = root / home_dir
    settings = Settings(root=root, home=home_dir.resolve())
    settings.pg_port = int(os.environ.get("BLINDFOLD_PG_PORT", raw.get("pg_port", settings.pg_port)))
    settings.pg_dsn = os.environ.get("BLINDFOLD_PG_DSN", raw.get("pg_dsn"))
    _merge_dataclass(settings.agent, raw.get("agent"))
    _merge_dataclass(settings.ollama, raw.get("ollama"))
    if os.environ.get("OLLAMA_HOST"):
        settings.ollama.url = ollama_url(os.environ["OLLAMA_HOST"])
    if os.environ.get("BLINDFOLD_OLLAMA_MODEL"):
        settings.ollama.model = os.environ["BLINDFOLD_OLLAMA_MODEL"]
    _merge_dataclass(settings.anomaly, raw.get("anomaly"))
    _merge_dataclass(settings.policy, raw.get("policy"))
    if os.environ.get("BLINDFOLD_AGENT_MODE"):
        settings.agent.mode = os.environ["BLINDFOLD_AGENT_MODE"]
    settings.routes.update(raw.get("routes") or {})
    return settings
