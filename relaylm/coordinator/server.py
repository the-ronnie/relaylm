"""Coordinator process: membership and leases, pipeline configuration, request scheduling.

    python -m relaylm.coordinator.server --config configs/local.toml [--microbatches N]
"""

from __future__ import annotations

import argparse
import logging
import queue
import signal
import threading
import time
import uuid
from concurrent import futures

import grpc

from relaylm import config as cfg
from relaylm import log as relaylog
from relaylm.coordinator.membership import HeartbeatOutcome, Membership, WorkerState
from relaylm.coordinator.scheduler import Request, Scheduler, SchedulerSettings
from relaylm.model.spec import ModelSpec, resolve_model_dir
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc

log = logging.getLogger("coordinator")

RPC_TIMEOUT_S = 10.0


class Detokenizer:
    """Turns a growing list of token ids into text pieces without splitting characters."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.text = ""

    def add(self, token_id: int) -> str:
        if self.tokenizer is None:
            return ""
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids)
        if text.endswith("�"):  # incomplete multi-byte character: wait for more
            return ""
        piece, self.text = text[len(self.text):], text
        return piece


class CoordinatorService(pb_grpc.CoordinatorServicer):
    def __init__(self, coordinator: "Coordinator"):
        self.c = coordinator

    def Heartbeat(self, request, context):
        m = self.c.membership
        outcome = m.heartbeat(request.worker_id, request.role, request.address,
                              request.gpu_name, request.incarnation)
        if outcome is HeartbeatOutcome.REJECTED:
            log.warning("rejected heartbeat from %s (incarnation %d): already declared failed",
                        request.worker_id, request.incarnation)
            return pb.HeartbeatReply(accepted=False, current_epoch=m.epoch,
                                     reason="this incarnation was declared failed; restart to rejoin")
        if outcome in (HeartbeatOutcome.JOINED, HeartbeatOutcome.RESTARTED):
            log.info("worker %s %s: role=%s address=%s gpu=%s", request.worker_id,
                     outcome.value, request.role, request.address, request.gpu_name)
        return pb.HeartbeatReply(accepted=True, lease_ms=int(m.lease_s * 1000),
                                 current_epoch=m.epoch)

    def Status(self, request, context):
        now, members = self.c.membership.snapshot()
        return pb.StatusReply(
            epoch=self.c.membership.epoch,
            workers=[
                pb.WorkerStatus(
                    worker_id=x.worker_id, role=x.role, address=x.address,
                    gpu_name=x.gpu_name, state=x.state.value, heartbeats=x.heartbeats,
                    lease_remaining_ms=int((x.lease_expiry - now) * 1000),
                    last_heartbeat_age_ms=int((now - x.last_heartbeat) * 1000),
                )
                for x in sorted(members, key=lambda x: x.worker_id)
            ],
        )

    def Submit(self, request, context):
        c = self.c
        if request.resume_from_step:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "stream resume is added in Phase 3")
        if not c.ready.wait(timeout=60):
            context.abort(grpc.StatusCode.UNAVAILABLE, "pipeline is not configured yet")
        if request.prompt_token_ids:
            ids = list(request.prompt_token_ids)
        elif request.prompt and c.tokenizer is not None:
            ids = c.tokenizer(request.prompt).input_ids
        else:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT,
                          "send prompt_token_ids (this model has no tokenizer)"
                          if request.prompt else "empty prompt")
        req = Request(id=request.client_request_id or uuid.uuid4().hex[:12], prompt_ids=ids,
                      max_new_tokens=request.max_new_tokens
                      or c.config.scheduler.max_new_tokens)
        try:
            c.scheduler.submit(req)
        except KeyError as e:
            context.abort(grpc.StatusCode.ALREADY_EXISTS, str(e))
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        context.add_callback(lambda: c.scheduler.cancel(req.id))

        detok = Detokenizer(c.tokenizer)
        while True:
            try:
                event = req.events.get(timeout=1.0)
            except queue.Empty:
                if not context.is_active():
                    return
                continue
            if event.step:  # carries a token
                event.text = detok.add(event.token_id)
            yield event
            if event.finished:
                return

    def ReportTokens(self, request, context):
        return self.c.scheduler.on_tokens(request)

    def GrantCredit(self, request, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED,
                      "credit-based flow control is a tier-3 feature; "
                      "the micro-batch window bounds in-flight work")


class Coordinator:
    def __init__(self, config: cfg.ClusterConfig, port: int | None = None,
                 clock=time.monotonic, load_tokenizer: bool = True):
        t = config.timing
        self.config = config
        self.membership = Membership(t.lease_s, t.safety_margin_s, clock)
        self.ready = threading.Event()

        model_dir = resolve_model_dir(config.model.name, config.model.revision, weights=False)
        self.spec = ModelSpec.from_dir(model_dir)
        self.tokenizer = None
        if load_tokenizer and (model_dir / "tokenizer.json").exists():
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        eos = set(self.spec.eos_token_ids)
        if self.tokenizer is not None and self.tokenizer.eos_token_id is not None:
            eos.add(self.tokenizer.eos_token_id)   # same rule as the reference
        s = config.scheduler
        self.scheduler = Scheduler(
            SchedulerSettings(config.microbatches, s.max_batch_requests, s.max_batch_tokens,
                              s.max_new_tokens, self.spec.max_positions),
            eos, send=self._send_to_first_stage, release=self._queue_release, clock=clock,
        )

        self._stubs: dict[str, pb_grpc.StageStub] = {}
        self._channels: list[grpc.Channel] = []
        self._releases: queue.Queue = queue.Queue()
        self._port = config.coordinator.port if port is None else port
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=64))
        pb_grpc.add_CoordinatorServicer_to_server(CoordinatorService(self), self._server)
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._watch, name="lease-monitor", daemon=True),
            threading.Thread(target=self._release_loop, name="release", daemon=True),
        ]
        self.port: int | None = None

    # -------------------------------------------------------------- lifecycle

    def start(self) -> int:
        self.port = self._server.add_insecure_port(f"[::]:{self._port}")
        if self.port == 0:
            raise RuntimeError(f"could not bind port {self._port}")
        self._server.start()
        self.scheduler.start()
        for th in self._threads:
            th.start()
        log.info("listening on port %d (lease %.2fs, margin %.2fs, %d micro-batches)",
                 self.port, self.membership.lease_s, self.membership.safety_margin_s,
                 self.config.microbatches)
        return self.port

    def stop(self, grace: float = 1.0) -> None:
        self._stop.set()
        self.scheduler.stop()
        self._server.stop(grace).wait()
        for ch in self._channels:
            ch.close()

    def wait(self) -> None:
        self._server.wait_for_termination()

    # -------------------------------------------------------------- stages

    def _stub(self, worker: cfg.WorkerConfig) -> pb_grpc.StageStub:
        if worker.id not in self._stubs:
            ch = grpc.insecure_channel(worker.address)
            self._channels.append(ch)
            self._stubs[worker.id] = pb_grpc.StageStub(ch)
        return self._stubs[worker.id]

    def _configure_pipeline(self) -> bool:
        """Once every stage is alive, tell each one its place in the chain (new epoch)."""
        stages = self.config.stages
        _, members = self.membership.snapshot()
        alive = {m.worker_id for m in members if m.state is WorkerState.ALIVE}
        if not all(s.id in alive for s in stages):
            return False
        epoch = self.membership.epoch + 1
        for i, s in enumerate(stages):
            req = pb.ReconfigureRequest(
                epoch=epoch, worker_id=s.id, role=s.role,
                layer_start=s.layers[0], layer_end=s.layers[1],
                next_hop=stages[i + 1].address if i + 1 < len(stages) else "",
                is_first=i == 0, is_last=i == len(stages) - 1,
                coordinator=self.config.coordinator.address,
            )
            try:
                ack = self._stub(s).Reconfigure(req, timeout=RPC_TIMEOUT_S)
            except grpc.RpcError as e:
                log.warning("could not configure %s: %s", s.id, e.code().name)
                return False
            if not ack.accepted:
                log.warning("%s refused epoch %d: %s", s.id, epoch, ack.reason)
                return False
        self.membership.epoch = epoch
        self.scheduler.set_epoch(epoch)
        self.ready.set()
        log.info("pipeline configured at epoch %d: %s", epoch,
                 " -> ".join(f"{s.id}{list(s.layers)}" for s in stages))
        return True

    def _send_to_first_stage(self, batch: pb.ForwardBatch) -> bool:
        try:
            ack = self._stub(self.config.stages[0]).Forward(batch, timeout=RPC_TIMEOUT_S)
        except grpc.RpcError as e:
            log.error("first stage unreachable: %s", e.code().name)
            return False
        if not ack.accepted:
            log.error("first stage refused batch %d: %s", batch.batch_id, ack.reason)
        return ack.accepted

    def _queue_release(self, request_ids: list[str]) -> None:
        self._releases.put(list(request_ids))

    def _release_loop(self) -> None:
        while not self._stop.is_set():
            try:
                ids = self._releases.get(timeout=0.5)
            except queue.Empty:
                continue
            req = pb.ReleaseRequest(epoch=self.membership.epoch, request_ids=ids)
            for s in self.config.stages:
                try:
                    self._stub(s).Release(req, timeout=RPC_TIMEOUT_S)
                except grpc.RpcError as e:
                    log.warning("release on %s failed: %s", s.id, e.code().name)

    def _watch(self) -> None:
        interval = self.config.timing.heartbeat_interval_s / 2
        while not self._stop.wait(interval):
            for m in self.membership.check_leases():
                log.warning("worker %s declared failed: no heartbeat for %.2fs",
                            m.worker_id, self.membership.now() - m.last_heartbeat)
            if not self.ready.is_set():
                self._configure_pipeline()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--microbatches", type=int, default=None,
                        help="override [scheduler] microbatches (0 = one per stage)")
    args = parser.parse_args(argv)

    relaylog.setup("coordinator")
    config = cfg.with_overrides(cfg.load(args.config), microbatches=args.microbatches)
    coordinator = Coordinator(config)
    coordinator.start()

    def shutdown(signum, frame):
        log.info("shutting down (signal %d); scheduler stats %s", signum,
                 coordinator.scheduler.stats)
        threading.Thread(target=coordinator.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    coordinator.wait()


if __name__ == "__main__":
    main()
