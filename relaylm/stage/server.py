"""Stage or standby worker process.

    python -m relaylm.stage.server --config configs/local.toml --worker stage0

A stage loads its layer range at startup, then waits for the coordinator to configure it.
The standby only heartbeats for now; it gets the full model in Phase 3.
"""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
from concurrent import futures

import grpc

from relaylm import config as cfg
from relaylm import log as relaylog
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc
from relaylm.stage.runtime import StageRuntime

log = logging.getLogger("stage")


class StageService(pb_grpc.StageServicer):
    def __init__(self, runtime: StageRuntime):
        self.runtime = runtime

    def Forward(self, request, context):
        return self.runtime.forward(request)

    def Reconfigure(self, request, context):
        return self.runtime.reconfigure(request)

    def Release(self, request, context):
        return self.runtime.release(request)

    def GrantCredit(self, request, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED,
                      "credit-based flow control is a tier-3 feature")


class StandbyService(pb_grpc.StandbyServicer):
    def StreamCheckpoints(self, request_iterator, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "checkpoint streaming is added in Phase 3")


class Heartbeater:
    """Sends a heartbeat every interval and remembers the coordinator's answer."""

    def __init__(self, coordinator_address: str, worker: cfg.WorkerConfig, interval_s: float,
                 gpu_name: str, incarnation: int | None = None):
        self.worker = worker
        self.interval_s = interval_s
        self.request = pb.HeartbeatRequest(
            worker_id=worker.id, role=worker.role, address=worker.address,
            gpu_name=gpu_name, incarnation=incarnation or time.time_ns(),
        )
        self._channel = grpc.insecure_channel(coordinator_address)
        self._stub = pb_grpc.CoordinatorStub(self._channel)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self.registered = threading.Event()
        self.fenced = threading.Event()  # coordinator declared this incarnation failed
        self.sent = 0
        self.epoch_seen = lambda: 0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        self._channel.close()

    def _run(self) -> None:
        unreachable_logged = False
        while True:
            try:
                self.request.epoch_seen = self.epoch_seen()
                reply = self._stub.Heartbeat(self.request, timeout=self.interval_s)
                self.sent += 1
                unreachable_logged = False
                if not reply.accepted:
                    if not self.fenced.is_set():
                        log.error("coordinator rejected heartbeat: %s", reply.reason)
                    self.fenced.set()
                elif not self.registered.is_set():
                    log.info("registered with coordinator (lease %d ms, epoch %d)",
                             reply.lease_ms, reply.current_epoch)
                    self.registered.set()
            except grpc.RpcError as e:
                if not unreachable_logged:
                    log.warning("coordinator unreachable: %s", e.code().name)
                    unreachable_logged = True
            if self._stop.wait(self.interval_s):
                return


def pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    return torch.device("cpu"), "cpu"


def set_torch_threads(config: cfg.ClusterConfig, spec: cfg.WorkerConfig, device) -> int:
    """Give each stage process a fair share of CPU threads.

    By default every process uses all cores, so stages on one machine fight for them and
    can't overlap. On a GPU the CPU only launches kernels, so one thread is enough.
    RELAYLM_TORCH_THREADS overrides.
    """
    import os

    import torch

    threads = int(os.environ.get("RELAYLM_TORCH_THREADS", "0"))
    if not threads:
        if device.type == "cuda":
            threads = 1
        else:
            neighbours = sum(1 for w in config.stages if w.host == spec.host)
            threads = max(1, (os.cpu_count() or 1) // max(1, neighbours))
    torch.set_num_threads(threads)
    return threads


class Worker:
    def __init__(self, config: cfg.ClusterConfig, worker_id: str, port: int | None = None,
                 coordinator_address: str | None = None, gpu_name: str | None = None,
                 load_model: bool = True):
        self.spec = config.worker(worker_id)
        model = None
        if load_model and self.spec.role == "stage":
            model, gpu_name = self._load_model(config, gpu_name)
        elif gpu_name is None:
            gpu_name = pick_device()[1]
        self.runtime = StageRuntime(worker_id, model)

        self._port = self.spec.port if port is None else port
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
        pb_grpc.add_StageServicer_to_server(StageService(self.runtime), self._server)
        if self.spec.role == "standby":
            pb_grpc.add_StandbyServicer_to_server(StandbyService(), self._server)
        self.heartbeater = Heartbeater(
            coordinator_address or config.coordinator.address, self.spec,
            config.timing.heartbeat_interval_s, gpu_name or "unknown",
        )
        self.heartbeater.epoch_seen = lambda: self.runtime.epoch
        self.port: int | None = None

    def _load_model(self, config: cfg.ClusterConfig, gpu_name: str | None):
        from relaylm.determinism import enable_determinism
        from relaylm.model.qwen2 import StageModel
        from relaylm.model.spec import resolve_model_dir

        enable_determinism(0)
        device, detected = pick_device()
        set_torch_threads(config, self.spec, device)
        start = time.perf_counter()
        model_dir = resolve_model_dir(config.model.name, config.model.revision)
        a, b = self.spec.layers
        model = StageModel.load(model_dir, a, b, device)
        log.info("%s loaded layers [%d, %d) on %s in %.1fs", self.spec.id, a, b, detected,
                 time.perf_counter() - start)
        return model, gpu_name or detected

    def start(self) -> int:
        self.port = self._server.add_insecure_port(f"[::]:{self._port}")
        if self.port == 0:
            raise RuntimeError(f"could not bind port {self._port}")
        self._server.start()
        self.runtime.start()
        self.heartbeater.start()
        log.info("%s (%s) listening on port %d, layers=%s, gpu=%s", self.spec.id,
                 self.spec.role, self.port, self.spec.layers, self.heartbeater.request.gpu_name)
        return self.port

    def stop(self, grace: float = 1.0) -> None:
        self.heartbeater.stop()
        self._server.stop(grace).wait()
        self.runtime.stop()

    def wait(self) -> None:
        self._server.wait_for_termination()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--worker", required=True, help="worker id from the config")
    args = parser.parse_args(argv)

    relaylog.setup(args.worker)
    worker = Worker(cfg.load(args.config), args.worker)
    worker.start()

    def shutdown(signum, frame):
        log.info("shutting down (signal %d); stats %s", signum, worker.runtime.stats)
        threading.Thread(target=worker.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    worker.wait()


if __name__ == "__main__":
    main()
