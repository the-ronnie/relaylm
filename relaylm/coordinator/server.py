"""Coordinator process: membership and leases, pipeline configuration, request scheduling,
and recovery from stage failures.

    python -m relaylm.coordinator.server --config configs/local.toml [--microbatches N]

Recovery. A control thread watches for three signs that the pipeline is broken: a
serving worker's lease ran out, a serving worker came back as a new incarnation (it
crashed and restarted before its lease ran out), or a micro-batch got no result within
step_timeout_s (also a refused send). It then:

  1. pauses the scheduler, which fences the current epoch: from now on every result of
     that epoch is refused;
  2. gives each layer range whose worker is gone to a replacement: the restarted worker
     itself (strategy B waits for it), else the standby, else any live worker that serves
     nothing. With no candidate it waits until one registers;
  3. picks a restore point per running request: the longest KV prefix every stage of the
     new pipeline can provide. A surviving stage holds everything; a replacement holds
     what it has checkpointed for that range (nothing with strategy A, its local disk
     with B, the standby's host RAM with C), so it is asked first;
  4. sends Reconfigure with a new, strictly greater epoch to every stage of the new
     pipeline. Survivors cut their KV cache to the restore points, replacements fill it
     from their checkpoints, a spare loads its layers if it doesn't hold them;
  5. resumes the scheduler under the new epoch: every running request replays from its
     restore point, and tokens the client already has are dropped instead of sent again.

If a stage of the pipeline can't take the new epoch (for example its process is gone and
the connection is refused), the next attempt gives its layers to a spare at once instead
of waiting for its lease to run out. That is safe even if the stage is in fact alive: it
never gets the new epoch, so everything it still sends is refused. If a stage can't
provide the KV it was asked to keep, the next attempt keeps nothing (strategy A).

With strategy C every epoch also names a standby, which accepts KV checkpoints of that
epoch only. After the standby is promoted, the next live worker that serves nothing
(typically the crashed stage, restarted by the launcher) becomes the new standby, with
a reconfiguration that keeps all KV (only the micro-batches in flight are recomputed).

Epochs keep the system safe; leases only detect failures. A worker declared failed is
never reconfigured again, and its heartbeats are rejected, so it exits and can rejoin as
a new incarnation. Leases are checked even while a Reconfigure is outstanding, so a
worker that dies or freezes during a recovery is noticed on time.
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
QUERY_TIMEOUT_S = 2.0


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
    """One pipeline stage: which worker (incarnation) serves which layers."""
    worker_id: str
    layers: tuple[int, int]
    incarnation: int = 0


@dataclass
class Breakage:
    """Why the pipeline needs a new epoch, collected until the recovery finishes."""
    reasons: list[str]
    declared_at: float
    detect_s: float
    before: list[Placement]        # the pipeline that broke
    planned: bool = False          # nothing failed (a new standby is armed)
    changed: bool = False          # more went wrong while a recovery attempt was running
    waiting_logged: bool = False
    # Stages of `before` that could not take a new epoch -> their incarnation. They are
    # replaced if a spare is available, even though their lease hasn't run out.
    suspects: dict[str, int] = field(default_factory=dict)
    # (worker, incarnation) -> request -> most KV positions it may still hold, after the
    # attempts so far told it to cut its cache.
    caps: dict[tuple[str, int], dict[str, int]] = field(default_factory=dict)
    full_replay: bool = False      # a stage couldn't provide the KV asked for: keep none
    install_s: float = 0.0         # time spent in Reconfigure rounds that succeeded
    query_s: float = 0.0           # time spent asking replacements for their checkpoints


@dataclass
class RecoveryRecord:
    epoch: int
    reason: str
    replaced: list[str]
    detect_s: float
    wait_s: float
    reconfigure_s: float
    strategy: str
    query_s: float
    replay: Replay = field(repr=False)
    planned: bool = False

    def to_proto(self) -> pb.RecoveryEvent:
        r = self.replay
        return pb.RecoveryEvent(
            epoch=self.epoch, reason=self.reason, replaced=self.replaced,
            detect_s=self.detect_s, wait_s=self.wait_s, reconfigure_s=self.reconfigure_s,
            catch_up_s=r.catch_up_s or 0.0, caught_up=r.caught_up_at is not None,
            replayed_requests=r.requests, replayed_tokens=r.tokens,
            replay_mismatches=r.mismatches, strategy=self.strategy, kept_tokens=r.kept,
            checkpoint_query_s=self.query_s, planned=self.planned)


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
        if outcome is HeartbeatOutcome.RESTARTED:
            c.forget_channel(request.worker_id)
        if outcome is HeartbeatOutcome.RESTARTED and c.serving(request.worker_id):
            # The incarnation we configured is gone, and its KV cache with it.
            c.declare_broken(f"{request.worker_id} restarted")
        if outcome in (HeartbeatOutcome.JOINED, HeartbeatOutcome.RESTARTED):
            c.wake()                       # e.g. a spare to recover with, or a new standby
        return pb.HeartbeatReply(accepted=True, lease_ms=int(m.lease_s * 1000),
                                 current_epoch=m.epoch)

    def Status(self, request, context):
        c = self.c
        now, members = c.membership.snapshot()
        target = c.target
        return pb.StatusReply(
            epoch=c.membership.epoch,
            workers=[
                pb.WorkerStatus(
                    worker_id=x.worker_id, role=x.role, address=x.address,
                    gpu_name=x.gpu_name, state=x.state.value, heartbeats=x.heartbeats,
                    lease_remaining_ms=int((x.lease_expiry - now) * 1000),
                    last_heartbeat_age_ms=int((now - x.last_heartbeat) * 1000),
                    incarnation=x.incarnation,
                )
                for x in sorted(members, key=lambda x: x.worker_id)
            ],
            pipeline=[p.worker_id for p in c.pipeline],
            recoveries=[r.to_proto() for r in list(c.recoveries)],
            counters={k: int(v) for k, v in {**c.scheduler.stats, **c.stats}.items()},
            standby=target.worker_id if target else "",
            strategy=c.strategy, run_id=c.run_id,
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
        self.strategy = config.recovery.strategy
        self.membership = Membership(t.lease_s, t.safety_margin_s, clock)
        self.ready = threading.Event()     # set once the first epoch is installed
        self.run_id = uuid.uuid4().hex[:12]   # checkpoints of other runs are never restored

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
        self.target: Placement | None = None    # strategy C: the standby of this epoch
        self._installing: list[Placement] = []   # the pipeline a Reconfigure round targets
        self.recoveries: list[RecoveryRecord] = []
        self.stats = {"heartbeats_rejected": 0, "reconfigure_attempts": 0}
        self._lock = threading.Lock()
        self._broken: Breakage | None = None
        self._epoch_counter = 0            # highest epoch ever tried or seen
        self._retry_at = 0.0
        self._excluded: dict[str, int] = {}   # spare -> incarnation that failed Reconfigure
        self._bad_targets: dict[str, int] = {}   # worker -> incarnation that refused standby
        self._wake = threading.Event()

        self._channels: dict[str, grpc.Channel] = {}
        self._channels_lock = threading.Lock()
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
        r = self.config.recovery
        log.info("listening on port %d (lease %.2fs, margin %.2fs, %d micro-batches, "
                 "%s replay, strategy %s%s)", self.port, self.membership.lease_s,
                 self.membership.safety_margin_s, self.config.microbatches,
                 self.config.scheduler.replay, self.strategy,
                 f", checkpoint every {r.checkpoint_interval} steps"
                 if self.strategy != "A" else "")
        return self.port

    def stop(self, grace: float = 1.0) -> None:
        self._stop.set()
        self._wake.set()
        self.scheduler.stop()
        self._server.stop(grace).wait()
        with self._channels_lock:
            channels, self._channels = list(self._channels.values()), {}
        for ch in channels:
            ch.close()

    def wait(self) -> None:
        self._server.wait_for_termination()

    def wake(self) -> None:
        self._wake.set()

    # -------------------------------------------------------------- failure handling

    def serving(self, worker_id: str) -> bool:
        """In the pipeline, or in the one being installed (losing a spare mid-recovery
        matters too)."""
        return any(p.worker_id == worker_id for p in (*self.pipeline, *self._installing))

    def note_epoch_seen(self, epoch: int) -> None:
        with self._lock:
            self._epoch_counter = max(self._epoch_counter, epoch)

    def declare_broken(self, reason: str, detect_s: float = 0.0, planned: bool = False) -> None:
        """The current epoch can't make progress (or, planned, should be replaced): pause
        and install a new one."""
        with self._lock:
            if not self.ready.is_set():
                return            # the first configuration is still being set up
            if self._broken is None:
                self._broken = Breakage([reason], self.membership.now(), detect_s,
                                        before=list(self.pipeline), planned=planned)
                first = True
            else:
                self._broken.reasons.append(reason)
                self._broken.detect_s = max(self._broken.detect_s, detect_s)
                self._broken.planned &= planned
                self._broken.changed = True
                self._retry_at = 0.0     # news (e.g. a lease ran out): try again at once
                first = False
        if first:
            self.scheduler.pause()
            (log.info if planned else log.warning)("epoch %d %s: %s", self.membership.epoch,
                                                   "to be replaced" if planned else "broken",
                                                   reason)
        self._wake.set()

    def _control(self) -> None:
        interval = self.config.timing.heartbeat_interval_s / 2
        step_timeout = self.config.timing.step_timeout_s
        while not self._stop.is_set():
            self._wake.wait(interval)
            self._wake.clear()
            if self._stop.is_set():
                return
            self._check_leases()
            now = self.membership.now()
            if not self.ready.is_set():
                if now >= self._retry_at:
                    self._configure_initial()
                continue
            age = self.scheduler.oldest_inflight_age()
            if age > step_timeout and self._broken is None:
                self.declare_broken(f"no result for a micro-batch after {age:.1f}s")
            if self._broken is None and now >= self._retry_at:
                standby = self._new_standby()
                if standby is not None:
                    self.declare_broken(f"new standby {standby.worker_id}", planned=True)
            if self._broken is not None and now >= self._retry_at:
                self._recover()

    def _check_leases(self) -> None:
        now = self.membership.now()
        for m in self.membership.check_leases():
            age = now - m.last_heartbeat
            log.warning("worker %s declared failed: no heartbeat for %.2fs", m.worker_id, age)
            if self.serving(m.worker_id):
                self.declare_broken(f"{m.worker_id} lease expired", detect_s=age)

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
        pipeline = [Placement(p.worker_id, p.layers, alive[p.worker_id].incarnation)
                    for p in self.pipeline]
        target = self._pick_target(pipeline, alive)
        epoch = self._next_epoch()
        ok, _, _, target_ok = self._install(pipeline, epoch, {}, set(), target)
        with self._lock:
            self._installing = []
        if not ok:
            self._backoff()
            return
        with self._lock:
            self.pipeline = pipeline
            self.target = target if target_ok else None
            self.membership.epoch = epoch
            self.scheduler.set_epoch(epoch)
            self.ready.set()
        log.info("pipeline configured at epoch %d: %s%s", epoch, self._describe(pipeline),
                 f"; standby {self.target.worker_id}" if self.target else "")

    # -------------------------------------------------------------- choosing workers

    def _pick_spare(self, p: Placement, alive: dict[str, Member], used: set[str],
                    breakage: Breakage) -> str | None:
        """A live worker serving nothing to take over p's layers.

        A: one that already holds these layers (a restarted stage), then the standby, then
        any other. B: only the restarted worker itself (it has the checkpoints), until
        restart_wait_s has passed. C: the standby first (it has weights and checkpoints).
        """
        if self.strategy == "B" and (self.membership.now() - breakage.declared_at
                                     < self.config.recovery.restart_wait_s):
            return None          # the same worker id, restarted, is handled as "usable"
        target = self.target.worker_id if self.target else None

        def rank(m: Member):
            w = self.config.worker(m.worker_id)
            return (0 if self.strategy == "C" and m.worker_id == target
                    else 1 if w.layers == p.layers else 2 if w.role == "standby" else 3,
                    m.worker_id)

        spares = [m for wid, m in alive.items()
                  if wid not in used and self._excluded.get(wid) != m.incarnation]
        return min(spares, key=rank).worker_id if spares else None

    def _pick_target(self, pipeline: list[Placement],
                     alive: dict[str, Member]) -> Placement | None:
        """Strategy C: the worker to keep KV checkpoints. The configured standby if it
        serves nothing, else any live worker that serves nothing."""
        if self.strategy != "C":
            return None
        serving = {p.worker_id for p in pipeline}
        cands = [m for wid, m in alive.items() if wid not in serving
                 and self._excluded.get(wid) != m.incarnation
                 and self._bad_targets.get(wid) != m.incarnation]
        if not cands:
            return None
        m = min(cands, key=lambda m: (self.config.worker(m.worker_id).role != "standby",
                                      m.worker_id))
        return Placement(m.worker_id, (0, 0), m.incarnation)

    def _new_standby(self) -> Placement | None:
        """Strategy C: a worker to arm as standby, if the current one is gone (promoted,
        dead or restarted) and someone can take its place."""
        if self.strategy != "C":
            return None
        alive = self._alive()
        t = self.target
        if t is not None and t.worker_id in alive \
                and alive[t.worker_id].incarnation == t.incarnation:
            return None
        return self._pick_target(self.pipeline, alive)

    # -------------------------------------------------------------- restore points

    def _restore_points(self, new: list[Placement], breakage: Breakage) -> dict[str, int]:
        """Per running request, the KV length every stage of `new` can provide."""
        lengths = self.scheduler.running_lengths()
        if not lengths:
            return {}
        if breakage.full_replay:
            return {rid: 0 for rid in lengths}
        # Step n + 1 needs generated token n, so at most prompt + generated - 1.
        points = {rid: p + g - 1 if g else 0 for rid, (p, g) in lengths.items()}
        prev = set(self.pipeline)
        replacements = [p for p in new if p not in prev]
        for p in new:
            for rid, cap in breakage.caps.get((p.worker_id, p.incarnation), {}).items():
                if rid in points and p in prev:
                    points[rid] = min(points[rid], cap)
        if replacements:
            held = self._query_checkpoints(replacements, breakage)
            for p in replacements:
                have = held.get(p.worker_id, {})
                for rid in points:
                    points[rid] = min(points[rid], have.get(rid, 0))
        return {rid: (n if n >= lengths[rid][0] else 0) for rid, n in points.items()}

    def _query_checkpoints(self, placements: list[Placement],
                           breakage: Breakage) -> dict[str, dict[str, int]]:
        """Ask each replacement which checkpoints it holds for its new layers. Strategy A
        writes none, so nobody is asked."""
        if self.strategy == "A":
            return {}
        start = self.membership.now()
        calls = {p.worker_id: pb_grpc.StandbyStub(self._channel(p.worker_id))
                 .ListCheckpoints.future(pb.CheckpointQuery(
                     layer_start=p.layers[0], layer_end=p.layers[1], run_id=self.run_id),
                     timeout=QUERY_TIMEOUT_S)
                 for p in placements}
        held = {}
        for wid, call in calls.items():
            try:
                held[wid] = {h.request_id: h.kv_length for h in call.result().held}
            except grpc.RpcError as e:
                log.warning("could not ask %s for its checkpoints: %s", wid, e.code().name)
        breakage.query_s += self.membership.now() - start
        return held

    # -------------------------------------------------------------- recovery

    def _recover(self) -> None:
        breakage = self._broken
        alive = self._alive()

        def usable(wid: str) -> bool:
            return wid in alive and breakage.suspects.get(wid) != alive[wid].incarnation

        used = {p.worker_id for p in self.pipeline if p.worker_id in alive}
        new = []
        for p in self.pipeline:
            if usable(p.worker_id):
                new.append(Placement(p.worker_id, p.layers, alive[p.worker_id].incarnation))
                continue
            spare = self._pick_spare(p, alive, used, breakage)
            if spare is None:
                if p.worker_id in alive:   # a suspect, but nobody can replace it: try again
                    new.append(Placement(p.worker_id, p.layers, alive[p.worker_id].incarnation))
                    continue
                if not breakage.waiting_logged:
                    log.warning("no %s to take layers %s from %s; waiting",
                                "restart" if self.strategy == "B" else "spare",
                                list(p.layers), p.worker_id)
                    breakage.waiting_logged = True
                return
            used.add(spare)
            new.append(Placement(spare, p.layers, alive[spare].incarnation))

        target = self._pick_target(new, alive)
        with self._lock:
            breakage.changed = False
        keep = self._restore_points(new, breakage)
        prev = set(self.pipeline)
        restore = {p.worker_id for p in new if p not in prev}
        for p in new:          # whatever happens now, nobody holds more than this
            caps = breakage.caps.setdefault((p.worker_id, p.incarnation), {})
            for rid, n in keep.items():
                caps[rid] = min(caps.get(rid, n), n)
        epoch = self._next_epoch()
        started = self.membership.now()
        ok, bad, kv_refused, target_ok = self._install(new, epoch, keep, restore, target)
        if not ok:
            learned = kv_refused and not breakage.full_replay
            breakage.full_replay |= kv_refused
            incumbents = {p.worker_id for p in self.pipeline}
            for wid in bad:
                if wid not in alive:
                    continue
                inc = alive[wid].incarnation
                failed = breakage.suspects if wid in incumbents else self._excluded
                if failed.get(wid) != inc:
                    failed[wid] = inc
                    learned = True
            with self._lock:
                self._installing = []
                if learned or breakage.changed:
                    self._retry_at = 0.0   # the next attempt uses other workers: go at once
                    self._wake.set()
                else:
                    self._backoff()
            return

        now = self.membership.now()
        breakage.install_s += now - started
        with self._lock:
            self.pipeline = new
            self.target = target if target_ok else None
            self._installing = []
            self.membership.epoch = epoch
            if breakage.changed:
                # Something else broke during the attempt: install yet another epoch
                # before resuming, so the replay doesn't run on a dying worker.
                self._wake.set()
                return
            # Resume under the lock: a failure declared from now on pauses the scheduler
            # after this resume, never before it.
            self._broken = None
            replay = self.scheduler.resume(epoch, keep)
        replaced = [f"{b.worker_id}->{n.worker_id}" for b, n in zip(breakage.before, new)
                    if b.worker_id != n.worker_id]
        record = RecoveryRecord(
            epoch, "; ".join(breakage.reasons), replaced, breakage.detect_s,
            wait_s=max(0.0, now - breakage.declared_at - breakage.install_s - breakage.query_s),
            reconfigure_s=breakage.install_s, strategy=self.strategy,
            query_s=breakage.query_s, replay=replay, planned=breakage.planned)
        self.recoveries.append(record)
        (log.info if breakage.planned else log.warning)(
            "%s at epoch %d (%s): waited %.3fs, reconfigured in %.3fs: %s%s; kept %d KV "
            "positions, replaying %d requests, %d tokens",
            "reconfigured" if breakage.planned else "recovered", epoch, record.reason,
            record.wait_s, record.reconfigure_s, self._describe(new),
            f"; standby {self.target.worker_id}" if self.target else "", replay.kept,
            replay.requests, replay.tokens)

    def _describe(self, pipeline: list[Placement]) -> str:
        return " -> ".join(f"{p.worker_id}{list(p.layers)}" for p in pipeline)

    # -------------------------------------------------------------- stages

    def _channel(self, worker_id: str) -> grpc.Channel:
        with self._channels_lock:
            if worker_id not in self._channels:
                self._channels[worker_id] = channel(self.config.worker(worker_id).address)
            return self._channels[worker_id]

    def _stub(self, worker_id: str) -> pb_grpc.StageStub:
        return pb_grpc.StageStub(self._channel(worker_id))

    def forget_channel(self, worker_id: str) -> None:
        """A new incarnation is listening: connect afresh. The old channel may still be
        backing off after the old process died, and would fail the first calls."""
        with self._channels_lock:
            old = self._channels.pop(worker_id, None)
        if old is not None:
            old.close()

    def _install(self, pipeline: list[Placement], epoch: int, keep: dict[str, int],
                 restore: set[str], target: Placement | None
                 ) -> tuple[bool, list[str], bool, bool]:
        """Reconfigure every stage of `pipeline` (and the standby) to `epoch`, in
        parallel. Returns (all stages accepted, workers that didn't, a stage couldn't
        provide the KV asked for, the standby accepted).

        A spare may take a while to load its layers, so leases keep being checked while
        the calls are outstanding, and a call to a worker declared failed meanwhile is
        abandoned instead of waiting for its timeout.

        `pipeline` counts as serving from now on (a spare that dies or restarts marks the
        recovery as changed); the caller clears that, together with switching over.
        """
        self.stats["reconfigure_attempts"] += 1
        timeout = self.config.timing.reconfigure_timeout_s
        rec = self.config.recovery
        interval = rec.checkpoint_interval if self.strategy in ("B", "C") else 0
        keep_list = [pb.KVLength(request_id=r, kv_length=n) for r, n in keep.items()]
        target_address = self.config.worker(target.worker_id).address if target else ""
        calls = {}
        progress = threading.Event()
        with self._lock:
            self._installing = list(pipeline)
        try:
            for i, p in enumerate(pipeline):
                last = i == len(pipeline) - 1
                req = pb.ReconfigureRequest(
                    epoch=epoch, worker_id=p.worker_id, role="stage",
                    layer_start=p.layers[0], layer_end=p.layers[1],
                    next_hop="" if last else self.config.worker(pipeline[i + 1].worker_id).address,
                    is_first=i == 0, is_last=last, coordinator=self.config.coordinator.address,
                    keep=keep_list, restore=p.worker_id in restore,
                    checkpoint_to=target_address, checkpoint_interval=interval,
                    checkpoint_local=self.strategy == "B", run_id=self.run_id,
                )
                calls[p.worker_id] = self._stub(p.worker_id).Reconfigure.future(req, timeout=timeout)
            if target is not None:
                req = pb.ReconfigureRequest(epoch=epoch, worker_id=target.worker_id,
                                            role="standby", run_id=self.run_id)
                calls[target.worker_id] = self._stub(target.worker_id).Reconfigure.future(
                    req, timeout=timeout)
            for c in calls.values():
                c.add_done_callback(lambda _: progress.set())
            while not all(c.done() for c in calls.values()):
                progress.wait(0.05)
                progress.clear()
                if self._stop.is_set():
                    for c in calls.values():
                        c.cancel()
                    break
                self._check_leases()
                alive = self._alive()
                for wid, c in calls.items():
                    if not c.done() and wid not in alive:
                        log.warning("abandoning epoch %d on %s: declared failed", epoch, wid)
                        c.cancel()
        except BaseException:
            for c in calls.values():
                c.cancel()
            with self._lock:
                self._installing = []
            raise

        bad, kv_refused, target_ok = [], False, target is not None
        for wid, c in calls.items():
            is_target = target is not None and wid == target.worker_id
            try:
                ack = c.result()
                problem = "" if ack.accepted else ack.reason
            except grpc.FutureCancelledError:
                problem = "cancelled"
            except grpc.RpcError as e:
                problem = e.code().name
            if not problem:
                continue
            log.warning("%s did not take epoch %d%s: %s", wid, epoch,
                        " as standby" if is_target else "", problem)
            if is_target:
                target_ok = False
                if wid in self._alive():
                    self._bad_targets[wid] = target.incarnation
            elif problem.startswith("kv:"):
                kv_refused = True
            else:
                bad.append(wid)
        return not bad and not kv_refused, bad, kv_refused, target_ok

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
            # In parallel and without waiting: a paused stage must not hold up the others.
            workers = [p.worker_id for p in self.pipeline]
            if self.target is not None:
                workers.append(self.target.worker_id)      # drop its checkpoints too
            for wid in workers:
                call = self._stub(wid).Release.future(req, timeout=RPC_TIMEOUT_S)
                call.add_done_callback(lambda c, wid=wid: self._release_done(wid, c))

    @staticmethod
    def _release_done(worker_id: str, call) -> None:
        if call.cancelled():
            return
        e = call.exception()
        if e is not None:
            log.warning("release on %s failed: %s", worker_id,
                        e.code().name if isinstance(e, grpc.RpcError) else e)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--microbatches", type=int, default=None,
                        help="override [scheduler] microbatches (0 = one per stage)")
    parser.add_argument("--strategy", choices=cfg.STRATEGIES, default=None,
                        help="override [recovery] strategy")
    parser.add_argument("--checkpoint-interval", type=int, default=None,
                        help="override [recovery] checkpoint_interval")
    args = parser.parse_args(argv)

    relaylog.setup("coordinator")
    config = cfg.with_overrides(cfg.load(args.config), microbatches=args.microbatches,
                                strategy=args.strategy,
                                checkpoint_interval=args.checkpoint_interval)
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
