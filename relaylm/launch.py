"""Start the coordinator and every worker in a config as separate processes.

    python -m relaylm.launch --config configs/local.toml               # run until Ctrl-C
    python -m relaylm.launch --config configs/local.toml --duration 10 --check

Each process logs to <log-dir>/<name>.log. The timed run starts once every worker has
registered with the coordinator. With --check, the exit code is 0 only if every configured
worker is still registered and alive when the run ends (the Phase 0 gate).

GPU assignment: a worker's `gpu` is an index into the GPUs this launcher can see. If
CUDA_VISIBLE_DEVICES is already set (SLURM does this), the index picks from that list.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import grpc

from relaylm import config as cfg
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc


def gpu_env(worker: cfg.WorkerConfig, base: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    if worker.gpu is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env
    visible = base.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [x for x in visible.split(",") if x]
        if worker.gpu >= len(ids):
            raise cfg.ConfigError(f"{worker.id}: gpu {worker.gpu} but only {len(ids)} visible "
                                  f"(CUDA_VISIBLE_DEVICES={visible})")
        env["CUDA_VISIBLE_DEVICES"] = ids[worker.gpu]
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(worker.gpu)
    return env


def query_status(address: str, timeout_s: float = 5.0) -> pb.StatusReply:
    deadline = time.monotonic() + timeout_s
    with grpc.insecure_channel(address) as channel:
        stub = pb_grpc.CoordinatorStub(channel)
        while True:
            try:
                return stub.Status(pb.StatusRequest(), timeout=1.0)
            except grpc.RpcError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.2)


def all_registered(config: cfg.ClusterConfig) -> bool:
    try:
        status = query_status(config.coordinator.address, timeout_s=0.5)
    except grpc.RpcError:
        return False
    alive = {w.worker_id for w in status.workers if w.state == "alive"}
    return all(w.id in alive for w in config.workers)


def print_status(status: pb.StatusReply, config: cfg.ClusterConfig) -> bool:
    seen = {w.worker_id: w for w in status.workers}
    print(f"\nepoch {status.epoch}")
    print(f"{'worker':<10} {'role':<8} {'state':<8} {'beats':>6} {'lease ms':>9}  gpu")
    ok = True
    for spec in config.workers:
        w = seen.get(spec.id)
        if w is None:
            print(f"{spec.id:<10} {spec.role:<8} {'missing':<8}")
            ok = False
            continue
        print(f"{w.worker_id:<10} {w.role:<8} {w.state:<8} {w.heartbeats:>6} "
              f"{w.lease_remaining_ms:>9}  {w.gpu_name}")
        ok &= w.state == "alive" and w.heartbeats > 0
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--duration", type=float, default=0,
                        help="seconds to run once every worker has registered; 0 = until Ctrl-C")
    parser.add_argument("--startup-timeout", type=float, default=120,
                        help="seconds to wait for every worker to register")
    parser.add_argument("--check", action="store_true",
                        help="exit non-zero unless every worker is alive at the end")
    parser.add_argument("--log-dir", default=None)
    args = parser.parse_args(argv)

    config = cfg.load(args.config)
    log_dir = Path(args.log_dir or f"logs/{datetime.now():%Y%m%d-%H%M%S}")
    log_dir.mkdir(parents=True, exist_ok=True)
    config_path = str(config.source)

    commands = [("coordinator", [sys.executable, "-m", "relaylm.coordinator.server",
                                 "--config", config_path], dict(os.environ))]
    for w in config.workers:
        commands.append((w.id, [sys.executable, "-m", "relaylm.stage.server",
                                "--config", config_path, "--worker", w.id],
                         gpu_env(w, os.environ)))

    procs: dict[str, subprocess.Popen] = {}
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    print(f"logs in {log_dir}/")
    try:
        for name, cmd, env in commands:
            log_file = open(log_dir / f"{name}.log", "w")
            procs[name] = subprocess.Popen(cmd, env=env, stdout=log_file,
                                           stderr=subprocess.STDOUT)
            gpu = env.get("CUDA_VISIBLE_DEVICES", "-") if name != "coordinator" else "-"
            print(f"started {name:<12} pid {procs[name].pid:<8} CUDA_VISIBLE_DEVICES={gpu}")

        def exited():
            return [n for n, p in procs.items() if p.poll() is not None]

        # Startup (imports, later model loading) can take a while, so the timed run only
        # begins once every worker has registered.
        started = time.monotonic()
        ready, crashed = False, []
        while not stop and time.monotonic() - started < args.startup_timeout:
            crashed = exited()
            if crashed:
                break
            if all_registered(config):
                ready = True
                break
            time.sleep(0.5)
        if ready:
            print(f"all {len(config.workers)} workers registered after "
                  f"{time.monotonic() - started:.1f}s")
            deadline = time.monotonic() + args.duration if args.duration else None
            while not stop and (deadline is None or time.monotonic() < deadline):
                crashed = exited()
                if crashed:
                    break
                time.sleep(0.2)
        elif not crashed and not stop:
            print(f"not every worker registered within {args.startup_timeout:.0f}s")

        ok = ready and not crashed
        for name in crashed:
            print(f"{name} exited early with code {procs[name].returncode}; "
                  f"see {log_dir / (name + '.log')}")
        if procs["coordinator"].poll() is None:
            try:
                ok &= print_status(query_status(config.coordinator.address), config)
            except grpc.RpcError as e:
                print(f"could not reach coordinator: {e.code().name}")
                ok = False
        else:
            ok = False
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        for p in procs.values():
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()

    if args.check:
        print("\nPhase 0 gate:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
