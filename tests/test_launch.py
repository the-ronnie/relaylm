"""The Phase 0 gate: real processes started by the launcher exchange heartbeats."""

import subprocess
import sys

import pytest

from relaylm import launch
from tests.conftest import free_port


def write_config(path, ports):
    workers = "".join(
        f'\n[[workers]]\nid = "stage{i}"\nrole = "stage"\nhost = "localhost"\n'
        f"port = {ports[i + 1]}\ngpu = {i}\nlayers = [{8 * i}, {8 * (i + 1)}]\n"
        for i in range(3)
    )
    path.write_text(
        '[model]\nname = "Qwen/Qwen2.5-0.5B"\n\n'
        "[timing]\nheartbeat_interval_s = 0.2\nlease_s = 1.0\nsafety_margin_s = 0.3\n\n"
        f'[coordinator]\nhost = "localhost"\nport = {ports[0]}\n'
        + workers
        + f'\n[[workers]]\nid = "standby"\nrole = "standby"\nhost = "localhost"\n'
          f"port = {ports[4]}\ngpu = 3\n"
    )


@pytest.mark.integration
def test_launcher_gate_passes(tmp_path):
    config = tmp_path / "cluster.toml"
    write_config(config, [free_port() for _ in range(5)])
    result = subprocess.run(
        [sys.executable, "-m", "relaylm.launch", "--config", str(config), "--duration", "4",
         "--check", "--log-dir", str(tmp_path / "logs")],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Phase 0 gate: PASS" in result.stdout
    assert "registered with coordinator" in (tmp_path / "logs/stage0.log").read_text()


@pytest.mark.integration
def test_launcher_gate_fails_when_a_worker_crashes(tmp_path):
    import socket

    ports = [free_port() for _ in range(5)]
    config = tmp_path / "cluster.toml"
    write_config(config, ports)
    with socket.socket() as busy:  # stage1 cannot bind its port and exits
        busy.bind(("", ports[2]))
        busy.listen()
        result = subprocess.run(
            [sys.executable, "-m", "relaylm.launch", "--config", str(config), "--duration", "4",
             "--check", "--log-dir", str(tmp_path / "logs")],
            capture_output=True, text=True, timeout=60,
        )
    assert result.returncode == 1
    assert "stage1 exited early" in result.stdout
    assert "Phase 0 gate: FAIL" in result.stdout


def test_gpu_index_picks_from_visible_devices():
    from relaylm.config import WorkerConfig

    w = WorkerConfig(id="s", role="stage", host="h", port=1, gpu=2, layers=(0, 1))
    assert launch.gpu_env(w, {"CUDA_VISIBLE_DEVICES": "4,5,6,7"})["CUDA_VISIBLE_DEVICES"] == "6"
    assert launch.gpu_env(w, {})["CUDA_VISIBLE_DEVICES"] == "2"
