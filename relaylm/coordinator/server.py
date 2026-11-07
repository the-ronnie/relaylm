"""Coordinator process. Phase 0: membership, leases and status only.

    python -m relaylm.coordinator.server --config configs/local.toml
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
from relaylm.coordinator.membership import HeartbeatOutcome, Membership
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc

log = logging.getLogger("coordinator")


class CoordinatorService(pb_grpc.CoordinatorServicer):
    def __init__(self, membership: Membership):
        self.membership = membership

    def Heartbeat(self, request, context):
        outcome = self.membership.heartbeat(
            request.worker_id, request.role, request.address, request.gpu_name,
            request.incarnation,
        )
        if outcome is HeartbeatOutcome.REJECTED:
            log.warning("rejected heartbeat from %s (incarnation %d): already declared failed",
                        request.worker_id, request.incarnation)
            return pb.HeartbeatReply(
                accepted=False, current_epoch=self.membership.epoch,
                reason="this incarnation was declared failed; restart to rejoin",
            )
        if outcome in (HeartbeatOutcome.JOINED, HeartbeatOutcome.RESTARTED):
            log.info("worker %s %s: role=%s address=%s gpu=%s", request.worker_id,
                     outcome.value, request.role, request.address, request.gpu_name)
        return pb.HeartbeatReply(
            accepted=True, lease_ms=int(self.membership.lease_s * 1000),
            current_epoch=self.membership.epoch,
        )

    def Status(self, request, context):
        now, members = self.membership.snapshot()
        return pb.StatusReply(
            epoch=self.membership.epoch,
            workers=[
                pb.WorkerStatus(
                    worker_id=m.worker_id, role=m.role, address=m.address,
                    gpu_name=m.gpu_name, state=m.state.value, heartbeats=m.heartbeats,
                    lease_remaining_ms=int((m.lease_expiry - now) * 1000),
                    last_heartbeat_age_ms=int((now - m.last_heartbeat) * 1000),
                )
                for m in sorted(members, key=lambda m: m.worker_id)
            ],
        )

    def Submit(self, request, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "Submit is added in Phase 1")

    def ReportTokens(self, request, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "ReportTokens is added in Phase 1")

    def GrantCredit(self, request, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "GrantCredit is added in Phase 1")


class Coordinator:
    """gRPC server plus a thread that declares workers failed when their lease runs out."""

    def __init__(self, config: cfg.ClusterConfig, port: int | None = None,
                 clock=time.monotonic):
        t = config.timing
        self.config = config
        self.membership = Membership(t.lease_s, t.safety_margin_s, clock)
        self._port = config.coordinator.port if port is None else port
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
        pb_grpc.add_CoordinatorServicer_to_server(CoordinatorService(self.membership), self._server)
        self._stop = threading.Event()
        self._monitor = threading.Thread(target=self._watch_leases, name="lease-monitor",
                                         daemon=True)
        self.port: int | None = None

    def start(self) -> int:
        self.port = self._server.add_insecure_port(f"[::]:{self._port}")
        if self.port == 0:
            raise RuntimeError(f"could not bind port {self._port}")
        self._server.start()
        self._monitor.start()
        log.info("listening on port %d (lease %.2fs, margin %.2fs)", self.port,
                 self.membership.lease_s, self.membership.safety_margin_s)
        return self.port

    def _watch_leases(self) -> None:
        interval = self.config.timing.heartbeat_interval_s / 2
        while not self._stop.wait(interval):
            for m in self.membership.check_leases():
                log.warning("worker %s declared failed: no heartbeat for %.2fs",
                            m.worker_id, self.membership.now() - m.last_heartbeat)

    def stop(self, grace: float = 1.0) -> None:
        self._stop.set()
        self._server.stop(grace).wait()

    def wait(self) -> None:
        self._server.wait_for_termination()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    relaylog.setup("coordinator")
    coordinator = Coordinator(cfg.load(args.config))
    coordinator.start()

    def shutdown(signum, frame):
        log.info("shutting down (signal %d)", signum)
        threading.Thread(target=coordinator.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    coordinator.wait()


if __name__ == "__main__":
    main()
