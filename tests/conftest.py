import itertools
import random
import socket

import pytest

from relaylm import config as cfg
from tests.tiny_model import make_tiny_checkpoint

TINY_LAYERS = 6


# Test ports come from below the range the OS hands to outgoing connections (32768 and up
# on Linux): one from inside it can be taken between choosing it and binding it. The
# counter only moves forward, so no port is chosen twice in a run.
_PORTS = range(20000, 32000)
_next_port = itertools.count(random.randrange(len(_PORTS)))


def free_port() -> int:
    for i in _next_port:
        port = _PORTS[i % len(_PORTS)]
        with socket.socket() as s:
            try:
                s.bind(("", port))
            except OSError:
                continue
            return port


def free_ports(n: int) -> list[int]:
    return [free_port() for _ in range(n)]


def config_dict(model: str, heartbeat=0.05, lease=0.3, margin=0.1, ports=None,
                microbatches=0, num_layers=TINY_LAYERS, replay="exact",
                step_timeout=30.0, max_new_tokens=16, recovery=None, coordinator=None,
                timing=None, proxy=None) -> dict:
    """3 stages plus standby on localhost, fast timing so tests finish quickly."""
    ports = ports or free_ports(5)
    cuts = [0, num_layers // 3, 2 * num_layers // 3, num_layers]
    workers = [
        {"id": f"stage{i}", "role": "stage", "host": "localhost", "port": ports[i + 1],
         "gpu": i, "layers": [cuts[i], cuts[i + 1]]}
        for i in range(3)
    ]
    workers.append({"id": "standby", "role": "standby", "host": "localhost",
                    "port": ports[4], "gpu": 3})
    return {
        "model": {"name": str(model)},
        "timing": {"heartbeat_interval_s": heartbeat, "lease_s": lease,
                   "safety_margin_s": margin, "step_timeout_s": step_timeout,
                   **(timing or {})},
        "scheduler": {"microbatches": microbatches, "max_new_tokens": max_new_tokens,
                      "replay": replay},
        "recovery": dict(recovery or {}),
        "coordinator": {"host": "localhost", "port": ports[0], **(coordinator or {})},
        "workers": workers,
        **({"proxy": dict(proxy)} if proxy else {}),
    }


def make_config(model, **kw) -> cfg.ClusterConfig:
    return cfg.parse(config_dict(model, **kw))


def to_toml(data: dict) -> str:
    return cfg.to_toml(data)


@pytest.fixture(scope="session")
def tiny_ckpt(tmp_path_factory):
    return make_tiny_checkpoint(tmp_path_factory.mktemp("tiny-model"))


@pytest.fixture
def fast_config(tiny_ckpt):
    return make_config(tiny_ckpt)
