"""A stage's data path: accept micro-batches, compute them in order, pass results on.

Forward() only validates and queues, so upstream is never blocked by this stage's compute.
One compute thread owns the model and its KV cache (no locking needed); one sender thread
encodes results and sends them to the next stage, or tokens to the coordinator.

Releases and reconfigurations go through the compute queue too, so they never race with
a forward pass. A reconfiguration installs a new epoch: queued batches of older epochs
are skipped, the KV cache is dropped (strategy A replays requests from the prompt), and a
spare loads the layer range it was given. A send still waiting on a dead or paused
neighbour is abandoned as soon as a newer epoch is announced.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable

import grpc

from relaylm import tensor_codec
from relaylm.channels import channel
from relaylm.model.qwen2 import Slot, StageModel
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc

log = logging.getLogger("stage")

SEND_TIMEOUT_S = 10.0

Loader = Callable[[int, int], StageModel]   # (layer_start, layer_end) -> model


@dataclass(frozen=True)
class Route:
    epoch: int
    next_hop: str        # "" on the last stage
    is_first: bool
    is_last: bool
    coordinator: str


class StageRuntime:
    def __init__(self, worker_id: str, model: StageModel | None, loader: Loader | None = None):
        self.worker_id = worker_id
        self.model = model
        self._loader = loader
        self._route: Route | None = None
        self._announced = 0          # highest epoch a Reconfigure has asked for
        self._fenced = False
        self._stopping = False
        self._lock = threading.Lock()
        self._work: queue.Queue = queue.Queue()
        self._out: queue.Queue = queue.Queue()
        self._channels: dict[str, grpc.Channel] = {}   # used by the send thread only
        self._channels_epoch = 0
        # Cleared to freeze the worker as if it were SIGSTOPped (in-process fault tests).
        self.running = threading.Event()
        self.running.set()
        self._threads = [threading.Thread(target=self._compute_loop, name="compute", daemon=True),
                         threading.Thread(target=self._send_loop, name="send", daemon=True)]
        self.stats = {"batches": 0, "tokens": 0, "compute_s": 0.0, "errors": 0,
                      "reconfigures": 0, "stale_rejected": 0, "stale_dropped": 0,
                      "sends_abandoned": 0}

    @property
    def epoch(self) -> int:
        route = self._route
        return route.epoch if route else 0

    def start(self) -> None:
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self.running.set()
        with self._lock:             # no reconfigure can be queued behind "stop"
            self._stopping = True
            self._work.put(("stop", None))
        self._out.put(None)
        for t in self._threads:
            t.join(timeout=5)
        for ch in self._channels.values():
            ch.close()

    def fence(self) -> None:
        """The coordinator declared this worker failed: refuse all further work."""
        with self._lock:
            self._fenced = True
            self._route = None

    # -------------------------------------------------------------- RPC entry points

    def _ack(self, accepted: bool, reason: str = "") -> pb.Ack:
        return pb.Ack(accepted=accepted, current_epoch=self.epoch, reason=reason)

    def reconfigure(self, req: pb.ReconfigureRequest) -> pb.Ack:
        self.running.wait()
        if req.worker_id and req.worker_id != self.worker_id:
            return self._ack(False, f"this is {self.worker_id}, not {req.worker_id}")
        if req.role and req.role != "stage":
            return self._ack(False, f"role {req.role!r} is not supported yet")
        done: Future = Future()
        with self._lock:
            if self._fenced:
                return self._ack(False, "fenced: declared failed by the coordinator")
            if self._stopping:
                return self._ack(False, "shutting down")
            if req.epoch <= max(self.epoch, self._announced):
                return self._ack(False, f"stale epoch {req.epoch}")
            self._announced = req.epoch
            self._work.put(("reconfigure", (req, done)))
        return done.result()

    def forward(self, batch: pb.ForwardBatch) -> pb.Ack:
        self.running.wait()
        route = self._route
        if route is None:
            return self._ack(False, "fenced" if self._fenced else "not configured")
        if batch.epoch != route.epoch or batch.epoch < self._announced:
            # Fencing: an older epoch (or one not installed here yet).
            self.stats["stale_rejected"] += 1
            return self._ack(False, f"epoch {batch.epoch} != current {route.epoch}")
        self._work.put(("forward", batch))
        return self._ack(True)

    def release(self, req: pb.ReleaseRequest) -> pb.Ack:
        self.running.wait()
        if req.epoch < self.epoch:
            return self._ack(False, f"stale epoch {req.epoch}")
        self._work.put(("release", list(req.request_ids)))
        return self._ack(True)

    # -------------------------------------------------------------- threads

    def _apply(self, req: pb.ReconfigureRequest) -> pb.Ack:
        """Runs on the compute thread, so no forward pass is in progress."""
        layers = (req.layer_start, req.layer_end)
        model = self.model
        if model is None or (model.layer_start, model.layer_end) != layers:
            if self._loader is None:
                return self._ack(False, "no model loaded on this worker" if model is None else
                                 f"holds layers [{model.layer_start}, {model.layer_end}), "
                                 f"asked for [{layers[0]}, {layers[1]})")
            self.model = model = None      # free the old layers before loading new ones
            start = time.perf_counter()
            try:
                model = self._loader(*layers)
            except Exception as e:
                log.exception("could not load layers %s", list(layers))
                return self._ack(False, f"could not load layers {list(layers)}: {e}")
            self.model = model
            log.info("loaded layers [%d, %d) in %.1fs", *layers, time.perf_counter() - start)
        if req.is_first != model.is_first or req.is_last != model.is_last:
            return self._ack(False, "first/last flags don't match the loaded layers")
        dropped = len(model.cache)
        model.release(model.cache.request_ids())
        with self._lock:
            if self._fenced:
                return self._ack(False, "fenced: declared failed by the coordinator")
            self._route = Route(req.epoch, req.next_hop, req.is_first, req.is_last,
                                req.coordinator)
        self.stats["reconfigures"] += 1
        log.info("epoch %d: layers [%d, %d), next hop %s; dropped KV of %d requests",
                 req.epoch, req.layer_start, req.layer_end,
                 req.next_hop or f"coordinator {req.coordinator}", dropped)
        return self._ack(True)

    def _compute_loop(self) -> None:
        while True:
            kind, item = self._work.get()
            self.running.wait()
            if kind == "stop":
                return
            if kind == "reconfigure":
                req, done = item
                done.set_result(self._apply(req))
                continue
            if self.model is None:
                continue
            if kind == "release":
                self.model.release(item)
                continue
            route = self._route
            if route is None or item.epoch != route.epoch or item.epoch < self._announced:
                self.stats["stale_dropped"] += 1
                continue  # reconfigured while queued
            slots = [Slot(s.request_id, s.step, s.num_tokens, s.kv_length) for s in item.slots]
            start = time.perf_counter()
            try:
                if route.is_first:
                    out = self.model.forward(slots, token_ids=tensor_codec.decode_torch(item.token_ids))
                else:
                    out = self.model.forward(slots, hidden=tensor_codec.decode_torch(item.hidden))
            except Exception:
                self.stats["errors"] += 1
                log.exception("batch %d failed", item.batch_id)
                continue
            self.stats["batches"] += 1
            self.stats["tokens"] += sum(s.num_tokens for s in slots)
            self.stats["compute_s"] += time.perf_counter() - start
            self._out.put((route, item, out))

    def _stub(self, address: str, kind, epoch: int):
        if epoch > self._channels_epoch:
            # New epoch, new connections: a channel to a neighbour that died may still be
            # backing off, and would fail the first sends to its replacement or restart.
            for ch in self._channels.values():
                ch.close()
            self._channels.clear()
            self._channels_epoch = epoch
        if address not in self._channels:
            self._channels[address] = channel(address)
        return kind(self._channels[address])

    def _superseded(self, epoch: int) -> bool:
        return self._announced > epoch or self._fenced

    def _call(self, method, msg, epoch: int):
        """Send msg; give up early if a newer epoch is announced while waiting.

        Without this, a send to a paused neighbour would hold up every later result
        (including the new epoch's) until SEND_TIMEOUT_S runs out.
        """
        call = method.future(msg, timeout=SEND_TIMEOUT_S)
        while True:
            try:
                return call.result(timeout=0.05)
            except grpc.FutureTimeoutError:
                if self._superseded(epoch):
                    call.cancel()
                    self.stats["sends_abandoned"] += 1
                    return None

    def _send_loop(self) -> None:
        while True:
            entry = self._out.get()
            if entry is None:
                return
            self.running.wait()
            route, batch, out = entry
            try:
                if route.is_last:
                    tokens = out.tolist()
                    msg = pb.TokenResult(epoch=batch.epoch, batch_id=batch.batch_id, tokens=[
                        pb.TokenOut(request_id=s.request_id, step=s.step, token_id=t)
                        for s, t in zip(batch.slots, tokens)])
                    method = self._stub(route.coordinator, pb_grpc.CoordinatorStub,
                                        batch.epoch).ReportTokens
                else:
                    msg = pb.ForwardBatch(epoch=batch.epoch, batch_id=batch.batch_id,
                                          slots=batch.slots, hidden=tensor_codec.encode(out))
                    method = self._stub(route.next_hop, pb_grpc.StageStub, batch.epoch).Forward
                ack = self._call(method, msg, batch.epoch)
                if ack is not None and not ack.accepted:
                    log.warning("batch %d (epoch %d) refused downstream: %s", batch.batch_id,
                                batch.epoch, ack.reason)
            except grpc.RpcError as e:
                self.stats["errors"] += 1
                log.warning("could not send batch %d downstream: %s", batch.batch_id,
                            e.code().name)
