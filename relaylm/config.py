"""Cluster configuration, loaded from a TOML file (see configs/)."""

from __future__ import annotations

import os
import socket
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

ROLES = ("stage", "standby")
REPLAY_MODES = ("exact", "prefill")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    revision: str = "main"
    dtype: str = "float32"


@dataclass(frozen=True)
class Timing:
    heartbeat_interval_s: float = 0.5
    lease_s: float = 2.0
    # Extra wait on top of the lease before declaring failure. Leases are measured only on
    # the coordinator's clock, so this absorbs network delay and scheduling jitter.
    safety_margin_s: float = 0.5
    # A micro-batch with no result after this long is treated as lost: the coordinator
    # installs a new epoch and replays. Crashes and pauses are caught sooner by leases.
    step_timeout_s: float = 30.0
    # How long a stage may take to apply Reconfigure, including a spare loading weights.
    reconfigure_timeout_s: float = 120.0


@dataclass(frozen=True)
class SchedulerConfig:
    # Micro-batch groups in flight at once; 0 = one per stage, enough to keep every
    # stage busy. Each request belongs to one group for its whole life.
    microbatches: int = 0
    max_batch_requests: int = 32      # requests per micro-batch
    max_batch_tokens: int = 4096      # tokens per micro-batch iteration (prompt tokens + 1 per decode)
    max_new_tokens: int = 64          # used when a request doesn't say
    # How requests rebuild their KV cache after a reconfiguration (strategy A).
    # exact: the prompt, then each generated token one step at a time, so the cache is
    #   rebuilt by the same operations as before (bit-identical at batch size 1).
    # prefill: prompt plus generated tokens in one pass. Faster, but the different shapes
    #   can change rounding, so outputs may diverge; report match rate.
    replay: str = "exact"


@dataclass(frozen=True)
class CoordinatorConfig:
    host: str
    port: int

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class WorkerConfig:
    id: str
    role: str
    host: str
    port: int
    gpu: int | None = None
    layers: tuple[int, int] | None = None  # [start, end); None for the standby

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class ClusterConfig:
    model: ModelConfig
    timing: Timing
    coordinator: CoordinatorConfig
    workers: tuple[WorkerConfig, ...]
    scheduler: SchedulerConfig = SchedulerConfig()
    source: Path | None = None

    @property
    def microbatches(self) -> int:
        return self.scheduler.microbatches or len(self.stages)

    def worker(self, worker_id: str) -> WorkerConfig:
        for w in self.workers:
            if w.id == worker_id:
                return w
        raise ConfigError(f"no worker named {worker_id!r} in config")

    @property
    def stages(self) -> tuple[WorkerConfig, ...]:
        return tuple(w for w in self.workers if w.role == "stage")


def _host(value: str) -> str:
    # "auto" = this machine's hostname, so one config works on any SLURM node.
    return socket.gethostname() if value == "auto" else value


def _apply_port_base(data: dict) -> dict:
    """RELAYLM_PORT_BASE=N renumbers ports: coordinator N, workers N+1, N+2, ...

    Lets two jobs share a node without port clashes (the SLURM scripts set it from the
    job id). Child processes inherit the variable, so every process agrees.
    """
    base = os.environ.get("RELAYLM_PORT_BASE")
    if not base:
        return data
    base = int(base)
    data = {**data, "coordinator": {**data["coordinator"], "port": base}}
    data["workers"] = [{**w, "port": base + 1 + i} for i, w in enumerate(data["workers"])]
    return data


def parse(data: dict, source: Path | None = None) -> ClusterConfig:
    data = _apply_port_base(data)
    try:
        model = ModelConfig(**data["model"])
        timing = Timing(**data.get("timing", {}))
        scheduler = SchedulerConfig(**data.get("scheduler", {}))
        c = data["coordinator"]
        coordinator = CoordinatorConfig(host=_host(c["host"]), port=int(c["port"]))
        workers = tuple(
            WorkerConfig(
                id=w["id"],
                role=w["role"],
                host=_host(w["host"]),
                port=int(w["port"]),
                gpu=w.get("gpu"),
                layers=tuple(w["layers"]) if "layers" in w else None,
            )
            for w in data["workers"]
        )
    except (KeyError, TypeError) as e:
        raise ConfigError(f"malformed config: {e}") from e

    config = ClusterConfig(model, timing, coordinator, workers, scheduler, source)
    validate(config)
    return config


def with_overrides(config: ClusterConfig, microbatches: int | None = None) -> ClusterConfig:
    if microbatches is None:
        return config
    if microbatches < 0:
        raise ConfigError("microbatches must be >= 0")
    return replace(config, scheduler=replace(config.scheduler, microbatches=microbatches))


def load(path: str | Path) -> ClusterConfig:
    path = Path(path)
    with path.open("rb") as f:
        return parse(tomllib.load(f), source=path.resolve())


def validate(config: ClusterConfig) -> None:
    t = config.timing
    if t.heartbeat_interval_s <= 0 or t.lease_s <= 0 or t.safety_margin_s < 0:
        raise ConfigError("timing values must be positive")
    if t.lease_s < 2 * t.heartbeat_interval_s:
        raise ConfigError("lease_s must cover at least two heartbeat intervals")
    if t.step_timeout_s <= t.lease_s + t.safety_margin_s or t.reconfigure_timeout_s <= 0:
        raise ConfigError("step_timeout_s must be longer than lease_s + safety_margin_s, "
                          "so leases catch crashes first")

    ids = [w.id for w in config.workers]
    if len(set(ids)) != len(ids):
        raise ConfigError("worker ids must be unique")
    endpoints = [w.address for w in config.workers] + [config.coordinator.address]
    if len(set(endpoints)) != len(endpoints):
        raise ConfigError("every process needs its own host:port")

    for w in config.workers:
        if w.role not in ROLES:
            raise ConfigError(f"{w.id}: role must be one of {ROLES}")
        if w.role == "stage" and w.layers is None:
            raise ConfigError(f"{w.id}: a stage needs a layer range")
        if w.role == "standby" and w.layers is not None:
            raise ConfigError(f"{w.id}: the standby holds all layers; give it no layer range")

    s = config.scheduler
    if s.microbatches < 0 or s.max_batch_requests < 1 or s.max_batch_tokens < 1 \
            or s.max_new_tokens < 1:
        raise ConfigError("scheduler values must be positive (microbatches may be 0)")
    if s.replay not in REPLAY_MODES:
        raise ConfigError(f"scheduler.replay must be one of {REPLAY_MODES}")

    stages = config.stages
    if not stages:
        raise ConfigError("need at least one stage")
    expected_start = 0
    for w in stages:
        start, end = w.layers
        if start != expected_start or end <= start:
            raise ConfigError(
                f"{w.id}: stage layer ranges must be contiguous and in order "
                f"(expected start {expected_start}, got [{start}, {end}))"
            )
        expected_start = end
