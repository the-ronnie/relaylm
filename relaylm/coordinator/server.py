"""Coordinator process: membership and leases, pipeline configuration, request scheduling,
and recovery from stage failures.

    python -m relaylm.coordinator.server --config configs/local.toml [--microbatches N]

Recovery (strategy A). A control thread watches for three signs that the pipeline is
broken: a serving worker's lease ran out, a serving worker came back as a new incarnation
(it crashed and restarted before its lease ran out), or a micro-batch got no result
within step_timeout_s (also a refused send). It then:

  1. pauses the scheduler, which fences the current epoch: from now on every result of
     that epoch is refused;
  2. gives each layer range whose worker is gone to a spare: a live worker that serves
     nothing, preferring one that already holds that range (a restarted stage), then
     the standby. With no spare it waits until one registers;
  3. sends Reconfigure with a new, strictly greater epoch to every stage of the new
     pipeline. Each drops its KV cache, and a spare loads its layer range;
  4. resumes the scheduler under the new epoch: every running request replays from the
     prompt, and tokens the client already has are dropped instead of sent again.

Epochs keep the system safe; leases only detect failures. A worker declared failed is
never reconfigured again, and its heartbeats are rejected, so it exits and can rejoin as
a new incarnation.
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
from dataclasses import dataclass, field

import grpc

from relaylm import config as cfg
from relaylm.channels import SERVER_OPTIONS, channel
from relaylm import log as relaylog
from relaylm.coordinator.membership import HeartbeatOutcome, Member, Membership, WorkerState
from relaylm.coordinator.scheduler import Replay, Request, Scheduler, SchedulerSettings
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


@dataclass(frozen=True)
class Placement:
    """One pipeline stage: which worker serves which layers."""
    worker_id: str
    layers: tuple[int, int]


@dataclass
class Breakage:
    """Why the pipeline needs a new epoch, collected until the recovery finishes."""
    reasons: list[str]
    declared_at: float
    detect_s: float
    changed: bool = False          # more went wrong while a recovery attempt was running
    waiting_logged: bool = False


@dataclass
class RecoveryRecord:
    epoch: int
    reason: str
    replaced: list[str]
    detect_s: float
    wait_s: float
    reconfigure_s: float
    replay: Replay = field(repr=False)

    def to_proto(self) -> pb.RecoveryEvent:
        r = self.replay
        return pb.RecoveryEvent(
            epoch=self.epoch, reason=self.reason, replaced=self.replaced,
            detect_s=self.detect_s, wait_s=self.wait_s, reconfigure_s=self.reconfigure_s,
            catch_up_s=r.catch_up_s or 0.0, caught_up=r.caught_up_at is not None,
            replayed_requests=r.requests, replayed_tokens=r.tokens,
            replay_mismatches=r.mismatches)


class CoordinatorService(pb_grpc.CoordinatorServicer):
    def __init__(self, coordinator: "Coordinator"):
        self.c = coordinator

    def Heartbeat(self, request, context):
        c = self.c
        m = c.membership
        outcome = m.heartbeat(request.worker_id, request.role, request.address,
                              request.gpu_name, request.incarnation)
        if outcome is HeartbeatOutcome.REJECTED:
            log.warning("rejected heartbeat from %s (incarnation %d): already declared failed",
                        request.worker_id, request.incarnation)
            c.stats["heartbeats_rejected"] += 1
            return pb.HeartbeatReply(accepted=False, current_epoch=m.epoch,
                                     reason="this incarnation was declared failed; restart to rejoin")
        c.note_epoch_seen(request.epoch_seen)
        if outcome in (HeartbeatOutcome.JOINED, HeartbeatOutcome.RESTARTED):
            log.info("worker %s %s: role=%s address=%s gpu=%s", request.worker_id,
                     outcome.value, request.role, request.address, request.gpu_name)
        if outcome is HeartbeatOutcome.RESTARTED and c.serving(request.worker_id):
            # The incarnation we configured is gone, and its KV cache with it.
            c.declare_broken(f"{request.worker_id} restarted")
        return pb.HeartbeatReply(accepted=True, lease_ms=int(m.lease_s * 1000),
                                 current_epoch=m.epoch)

    def Status(self, request, context):
        c = self.c
        now, members = c.membership.snapshot()
        return pb.StatusReply(
            epoch=c.membership.epoch,
            workers=[
                pb.WorkerStatus(
                    worker_id=x.worker_id, role=x.role, address=x.address,
                    gpu_name=x.gpu_name, state=x.state.value, heartbeats=x.heartbeats,
                    lease_remaining_ms=int((x.lease_expiry - now) * 1000),
                    last_heartbeat_age_ms=int((now - x.last_heartbeat) * 1000),
                )
                for x in sorted(members, key=lambda x: x.worker_id)
            ],
            pipeline=[p.worker_id for p in c.pipeline],
            recoveries=[r.to_proto() for r in list(c.recoveries)],
            counters={k: int(v) for k, v in {**c.scheduler.stats, **c.stats}.items()},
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
        self.ready = threading.Event()     # set once the first epoch is installed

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
                              s.max_new_tokens, self.spec.max_positions, s.replay),
            eos, send=self._send_to_first_stage, release=self._queue_release, clock=clock,
            on_lost=self.declare_broken,
        )

        # The promoted spare keeps the failed stage's layer range: no re-balancing.
        self.pipeline: list[Placement] = [Placement(w.id, w.layers) for w in config.stages]
        self.recoveries: list[RecoveryRecord] = []
        self.stats = {"heartbeats_rejected": 0, "reconfigure_attempts": 0}
        self._lock = threading.Lock()
        self._broken: Breakage | None = None
        self._epoch_counter = 0            # highest epoch ever tried or seen
        self._retry_at = 0.0
        self._excluded: dict[str, int] = {}   # spare -> incarnation that failed Reconfigure
        self._wake = threading.Event()

        self._stubs: dict[str, pb_grpc.StageStub] = {}
        self._channels: list[grpc.Channel] = []
        self._releases: queue.Queue = queue.Queue()
        self._port = config.coordinator.port if port is None else port
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=64),
                                   options=SERVER_OPTIONS)
        pb_grpc.add_CoordinatorServicer_to_server(CoordinatorService(self), self._server)
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._control, name="control", daemon=True),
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
        log.info("listening on port %d (lease %.2fs, margin %.2fs, %d micro-batches, "
                 "%s replay)", self.port, self.membership.lease_s,
                 self.membership.safety_margin_s, self.config.microbatches,
                 self.config.scheduler.replay)
        return self.port

    def stop(self, grace: float = 1.0) -> None:
        self._stop.set()
        self._wake.set()
        self.scheduler.stop()
        self._server.stop(grace).wait()
        for ch in self._channels:
            ch.close()

    def wait(self) -> None:
        self._server.wait_for_termination()

    # -------------------------------------------------------------- failure handling

    def serving(self, worker_id: str) -> bool:
        return any(p.worker_id == worker_id for p in self.pipeline)

    def note_epoch_seen(self, epoch: int) -> None:
        with self._lock:
            self._epoch_counter = max(self._epoch_counter, epoch)

    def declare_broken(self, reason: str, detect_s: float = 0.0) -> None:
        """The current epoch can't make progress: pause and install a new one."""
        with self._lock:
            if not self.ready.is_set():
                return            # the first configuration is still being set up
            if self._broken is None:
                self._broken = Breakage([reason], self.membership.now(), detect_s)
                first = True
            else:
                self._broken.reasons.append(reason)
                self._broken.detect_s = max(self._broken.detect_s, detect_s)
                self._broken.changed = True
                self._retry_at = 0.0     # news (e.g. a lease ran out): try again at once
                first = False
        if first:
            self.scheduler.pause()
            log.warning("epoch %d broken: %s", self.membership.epoch, reason)
        self._wake.set()

    def _control(self) -> None:
        interval = self.config.timing.heartbeat_interval_s / 2
        step_timeout = self.config.timing.step_timeout_s
        while not self._stop.is_set():
            self._wake.wait(interval)
            self._wake.clear()
            if self._stop.is_set():
                return
            now = self.membership.now()
            for m in self.membership.check_leases():
                age = now - m.last_heartbeat
                log.warning("worker %s declared failed: no heartbeat for %.2fs", m.worker_id, age)
                if self.serving(m.worker_id):
                    self.declare_broken(f"{m.worker_id} lease expired", detect_s=age)
            if not self.ready.is_set():
                if now >= self._retry_at:
                    self._configure_initial()
                continue
            age = self.scheduler.oldest_inflight_age()
            if age > step_timeout and self._broken is None:
                self.declare_broken(f"no result for a micro-batch after {age:.1f}s")
            if self._broken is not None and now >= self._retry_at:
                self._recover()

    def _next_epoch(self) -> int:
        with self._lock:
            self._epoch_counter = max(self._epoch_counter, self.membership.epoch) + 1
            return self._epoch_counter

    def _alive(self) -> dict[str, Member]:
        _, members = self.membership.snapshot()
        known = {w.id for w in self.config.workers}
        return {m.worker_id: m for m in members
                if m.state is WorkerState.ALIVE and m.worker_id in known}

    def _backoff(self) -> None:
        self._retry_at = self.membership.now() + min(1.0, self.config.timing.lease_s)

    def _configure_initial(self) -> None:
        """Once every configured stage is alive, install epoch 1 (or later)."""
        alive = self._alive()
        if not all(p.worker_id in alive for p in self.pipeline):
            return
        epoch = self._next_epoch()
        ok, _ = self._install(self.pipeline, epoch)
        if not ok:
            self._backoff()
            return
        self.membership.epoch = epoch
        self.scheduler.set_epoch(epoch)
        self.ready.set()
        log.info("pipeline configured at epoch %d: %s", epoch, self._describe(self.pipeline))

    def _pick_spare(self, layers: tuple[int, int], alive: dict[str, Member],
                    used: set[str]) -> str | None:
        """A live worker serving nothing: one that already holds these layers (a restarted
        stage), then the standby, then any other."""
        def rank(m: Member):
            w = self.config.worker(m.worker_id)
            return (0 if w.layers == layers else 1 if w.role == "standby" else 2, m.worker_id)

        spares = [m for wid, m in alive.items()
                  if wid not in used and self._excluded.get(wid) != m.incarnation]
        return min(spares, key=rank).worker_id if spares else None

    def _recover(self) -> None:
        breakage = self._broken
        alive = self._alive()
        used = {p.worker_id for p in self.pipeline if p.worker_id in alive}
        new, replaced = [], []
        for p in self.pipeline:
            if p.worker_id in alive:
                new.append(p)
                continue
            spare = self._pick_spare(p.layers, alive, used)
            if spare is None:
                if not breakage.waiting_logged:
                    log.warning("no spare to take layers %s from %s; waiting for a worker to "
                                "register", list(p.layers), p.worker_id)
                    breakage.waiting_logged = True
                return
            used.add(spare)
            new.append(Placement(spare, p.layers))
            replaced.append(f"{p.worker_id}->{spare}")

        epoch = self._next_epoch()
        with self._lock:
            breakage.changed = False
        started = self.membership.now()
        ok, bad = self._install(new, epoch)
        if not ok:
            for wid in bad:
                if wid in alive and not self.serving(wid):
                    self._excluded[wid] = alive[wid].incarnation   # a spare that failed
            self._backoff()
            return

        now = self.membership.now()
        with self._lock:
            self.pipeline = new
            self.membership.epoch = epoch
            if breakage.changed:
                # Something else broke during the attempt: install yet another epoch
                # before resuming, so the replay doesn't run on a dying worker.
                self._wake.set()
                return
            self._broken = None
        replay = self.scheduler.resume(epoch)
        record = RecoveryRecord(epoch, "; ".join(breakage.reasons), replaced, breakage.detect_s,
                                started - breakage.declared_at, now - started, replay)
        self.recoveries.append(record)
        log.warning("recovered at epoch %d (%s): waited %.3fs, reconfigured in %.3fs: %s; "
                    "replaying %d requests, %d tokens", epoch, record.reason, record.wait_s,
                    record.reconfigure_s, self._describe(new), replay.requests, replay.tokens)

    def _describe(self, pipeline: list[Placement]) -> str:
        return " -> ".join(f"{p.worker_id}{list(p.layers)}" for p in pipeline)

    # -------------------------------------------------------------- stages

    def _stub(self, worker_id: str) -> pb_grpc.StageStub:
        if worker_id not in self._stubs:
            ch = channel(self.config.worker(worker_id).address)
            self._channels.append(ch)
            self._stubs[worker_id] = pb_grpc.StageStub(ch)
        return self._stubs[worker_id]

    def _install(self, pipeline: list[Placement], epoch: int) -> tuple[bool, list[str]]:
        """Reconfigure every stage of `pipeline` to `epoch`, in parallel. Returns
        (all accepted, workers that didn't)."""
        self.stats["reconfigure_attempts"] += 1
        timeout = self.config.timing.reconfigure_timeout_s
        reqs = []
        for i, p in enumerate(pipeline):
            last = i == len(pipeline) - 1
            reqs.append(pb.ReconfigureRequest(
                epoch=epoch, worker_id=p.worker_id, role="stage",
                layer_start=p.layers[0], layer_end=p.layers[1],
                next_hop="" if last else self.config.worker(pipeline[i + 1].worker_id).address,
                is_first=i == 0, is_last=last, coordinator=self.config.coordinator.address,
            ))

        def one(req: pb.ReconfigureRequest) -> bool:
            try:
                ack = self._stub(req.worker_id).Reconfigure(req, timeout=timeout)
            except grpc.RpcError as e:
                log.warning("could not configure %s for epoch %d: %s", req.worker_id, epoch,
                            e.code().name)
                return False
            if not ack.accepted:
                log.warning("%s refused epoch %d: %s", req.worker_id, epoch, ack.reason)
            return ack.accepted

        with futures.ThreadPoolExecutor(len(reqs)) as pool:
            results = list(pool.map(one, reqs))
        bad = [r.worker_id for r, ok in zip(reqs, results) if not ok]
        return not bad, bad

    def _send_to_first_stage(self, batch: pb.ForwardBatch) -> bool:
        """True if accepted, or if a newer epoch made the batch irrelevant meanwhile."""
        call = self._stub(self.pipeline[0].worker_id).Forward.future(batch, timeout=RPC_TIMEOUT_S)
        while True:
            try:
                ack = call.result(timeout=0.05)
                break
            except grpc.FutureTimeoutError:
                if self.scheduler.epoch != batch.epoch:
                    call.cancel()          # e.g. the first stage is paused; we moved on
                    return True
            except grpc.FutureCancelledError:
                return True
            except grpc.RpcError as e:
                if self.scheduler.epoch == batch.epoch:
                    log.error("first stage unreachable: %s", e.code().name)
                return False
        if not ack.accepted and self.scheduler.epoch == batch.epoch:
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
            for p in list(self.pipeline):
                try:
                    self._stub(p.worker_id).Release(req, timeout=RPC_TIMEOUT_S)
                except grpc.RpcError as e:
                    log.warning("release on %s failed: %s", p.worker_id, e.code().name)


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
