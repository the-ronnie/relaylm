"""A stage's data path: accept micro-batches, compute them in order, pass results on.

Forward() only validates and queues, so upstream is never blocked by this stage's compute.
One compute thread owns the model and its KV cache (no locking needed); one sender thread
encodes results and sends them to the next stage, or tokens to the coordinator. Releases
go through the compute queue too, so they never race with a forward pass.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass

import grpc

from relaylm import tensor_codec
from relaylm.model.qwen2 import Slot, StageModel
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc

log = logging.getLogger("stage")

SEND_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class Route:
    epoch: int
    next_hop: str        # "" on the last stage
    is_first: bool
    is_last: bool
    coordinator: str


class StageRuntime:
    def __init__(self, worker_id: str, model: StageModel | None):
        self.worker_id = worker_id
        self.model = model
        self._route: Route | None = None
        self._lock = threading.Lock()
        self._work: queue.Queue = queue.Queue()
        self._out: queue.Queue = queue.Queue()
        self._channels: dict[str, grpc.Channel] = {}
        self._threads = [threading.Thread(target=self._compute_loop, name="compute", daemon=True),
                         threading.Thread(target=self._send_loop, name="send", daemon=True)]
        self.stats = {"batches": 0, "tokens": 0, "compute_s": 0.0, "errors": 0}

    @property
    def epoch(self) -> int:
        route = self._route
        return route.epoch if route else 0

    def start(self) -> None:
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._work.put(("stop", None))
        self._out.put(None)
        for t in self._threads:
            t.join(timeout=5)
        for ch in self._channels.values():
            ch.close()

    # -------------------------------------------------------------- RPC entry points

    def _ack(self, accepted: bool, reason: str = "") -> pb.Ack:
        return pb.Ack(accepted=accepted, current_epoch=self.epoch, reason=reason)

    def reconfigure(self, req: pb.ReconfigureRequest) -> pb.Ack:
        if self.model is None:
            return self._ack(False, "no model loaded on this worker")
        if (req.layer_start, req.layer_end) != (self.model.layer_start, self.model.layer_end):
            return self._ack(False, f"holds layers [{self.model.layer_start}, "
                                    f"{self.model.layer_end}), asked for "
                                    f"[{req.layer_start}, {req.layer_end})")
        if req.is_first != self.model.is_first or req.is_last != self.model.is_last:
            return self._ack(False, "first/last flags don't match the loaded layers")
        with self._lock:
            if req.epoch <= self.epoch:
                return self._ack(False, f"stale epoch {req.epoch}")
            self._route = Route(req.epoch, req.next_hop, req.is_first, req.is_last,
                                req.coordinator)
        log.info("epoch %d: layers [%d, %d), next hop %s", req.epoch, req.layer_start,
                 req.layer_end, req.next_hop or f"coordinator {req.coordinator}")
        return self._ack(True)

    def forward(self, batch: pb.ForwardBatch) -> pb.Ack:
        route = self._route
        if route is None:
            return self._ack(False, "not configured")
        if batch.epoch != route.epoch:  # fencing: stale (or not yet known) configuration
            return self._ack(False, f"epoch {batch.epoch} != current {route.epoch}")
        self._work.put(("forward", batch))
        return self._ack(True)

    def release(self, req: pb.ReleaseRequest) -> pb.Ack:
        if req.epoch < self.epoch:
            return self._ack(False, f"stale epoch {req.epoch}")
        self._work.put(("release", list(req.request_ids)))
        return self._ack(True)

    # -------------------------------------------------------------- threads

    def _compute_loop(self) -> None:
        while True:
            kind, item = self._work.get()
            if kind == "stop":
                return
            if kind == "release":
                self.model.release(item)
                continue
            route = self._route
            if route is None or item.epoch != route.epoch:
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

    def _stub(self, address: str, kind):
        if address not in self._channels:
            self._channels[address] = grpc.insecure_channel(address)
        return kind(self._channels[address])

    def _send_loop(self) -> None:
        while True:
            entry = self._out.get()
            if entry is None:
                return
            route, batch, out = entry
            try:
                if route.is_last:
                    tokens = out.tolist()
                    msg = pb.TokenResult(epoch=batch.epoch, batch_id=batch.batch_id, tokens=[
                        pb.TokenOut(request_id=s.request_id, step=s.step, token_id=t)
                        for s, t in zip(batch.slots, tokens)])
                    ack = self._stub(route.coordinator, pb_grpc.CoordinatorStub).ReportTokens(
                        msg, timeout=SEND_TIMEOUT_S)
                else:
                    msg = pb.ForwardBatch(epoch=batch.epoch, batch_id=batch.batch_id,
                                          slots=batch.slots, hidden=tensor_codec.encode(out))
                    ack = self._stub(route.next_hop, pb_grpc.StageStub).Forward(
                        msg, timeout=SEND_TIMEOUT_S)
                if not ack.accepted:
                    log.warning("batch %d refused downstream: %s", batch.batch_id, ack.reason)
            except grpc.RpcError as e:
                self.stats["errors"] += 1
                log.warning("could not send batch %d downstream: %s", batch.batch_id,
                            e.code().name)
