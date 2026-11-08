import socket

import pytest

from relaylm import config as cfg
from tests.tiny_model import make_tiny_checkpoint

TINY_LAYERS = 6


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def config_dict(model: str, heartbeat=0.05, lease=0.3, margin=0.1, ports=None,
                microbatches=0, num_layers=TINY_LAYERS, replay="exact",
                step_timeout=30.0, max_new_tokens=16, recovery=None, coordinator=None,
                timing=None, proxy=None) -> dict:
    """3 stages plus standby on localhost, fast timing so tests finish quickly."""
    ports = ports or [free_port() for _ in range(5)]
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
    def val(v):
        if isinstance(v, str):
            return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, list):
            return "[" + ", ".join(val(x) for x in v) + "]"
        return str(v)

    out = []
    for section in ("model", "timing", "scheduler", "recovery", "coordinator", "proxy"):
        if section not in data:
            continue
        out.append(f"[{section}]")
        out += [f"{k} = {val(v)}" for k, v in data[section].items()]
        out.append("")
    for w in data["workers"]:
        out.append("[[workers]]")
        out += [f"{k} = {val(v)}" for k, v in w.items()]
        out.append("")
    return "\n".join(out)


@pytest.fixture(scope="session")
def tiny_ckpt(tmp_path_factory):
    return make_tiny_checkpoint(tmp_path_factory.mktemp("tiny-model"))


@pytest.fixture
def fast_config(tiny_ckpt):
    return make_config(tiny_ckpt)
