import socket

import pytest

from relaylm import config as cfg


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def make_config(heartbeat=0.05, lease=0.3, margin=0.1, ports=None) -> cfg.ClusterConfig:
    """3 stages plus standby on localhost, fast timing so tests finish quickly."""
    ports = ports or [free_port() for _ in range(5)]
    workers = [
        {"id": f"stage{i}", "role": "stage", "host": "localhost", "port": ports[i + 1],
         "layers": [8 * i, 8 * (i + 1)]}
        for i in range(3)
    ]
    workers.append({"id": "standby", "role": "standby", "host": "localhost", "port": ports[4]})
    return cfg.parse({
        "model": {"name": "Qwen/Qwen2.5-0.5B"},
        "timing": {"heartbeat_interval_s": heartbeat, "lease_s": lease,
                   "safety_margin_s": margin},
        "coordinator": {"host": "localhost", "port": ports[0]},
        "workers": workers,
    })


@pytest.fixture
def fast_config():
    return make_config()
