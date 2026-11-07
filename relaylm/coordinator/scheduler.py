"""Iteration-level scheduler with continuous batching over several micro-batch groups.

Requests are spread over G groups (G = micro-batches in flight). Each group has at most one
micro-batch in the pipeline at a time, because a request's next step needs the token its
previous step produced. With G >= number of stages, every stage can be busy at once.

Whenever a group's tokens come back, the group is rebuilt for the next iteration: finished
requests leave, waiting requests join (continuous batching), and survivors send their
latest token. A new request's first iteration is its prefill (all prompt tokens).
"""

from __future__ import annotations

import itertools
import logging
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np

from relaylm import tensor_codec
from relaylm.rpc import relaylm_pb2 as pb

log = logging.getLogger("scheduler")


@dataclass(frozen=True)
class SchedulerSettings:
    microbatches: int
    max_batch_requests: int
    max_batch_tokens: int
    default_max_new_tokens: int
    max_context: int


class State(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    id: str
    prompt_ids: list[int]
    max_new_tokens: int
    events: "queue.Queue[pb.TokenEvent]" = field(default_factory=queue.Queue)
    generated: list[int] = field(default_factory=list)
    state: State = State.WAITING
    group: int | None = None
    cancelled: bool = False
    finish_reason: str = ""
    submitted_at: float = 0.0
    first_token_at: float | None = None
    finished_at: float | None = None


class Scheduler:
    def __init__(self, settings: SchedulerSettings, eos_ids: set[int],
                 send: Callable[[pb.ForwardBatch], bool],
                 release: Callable[[list[str]], None], clock=time.monotonic):
        self.settings = settings
        self.eos_ids = set(eos_ids)
        self._send = send
        self._release = release
        self._clock = clock
        self._cv = threading.Condition()
        self._requests: dict[str, Request] = {}
        self._waiting: deque[Request] = deque()
        self._groups: list[list[str]] = [[] for _ in range(settings.microbatches)]
        self._busy: list[int | None] = [None] * settings.microbatches  # batch id in flight
        self._inflight: dict[int, tuple[int, dict[str, int]]] = {}    # batch -> (group, rid->step)
        self._batch_ids = itertools.count(1)
        self._epoch = 0
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="scheduler", daemon=True)
        self.stats = {"batches": 0, "tokens": 0, "finished": 0}

    # -------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout=5)

    def set_epoch(self, epoch: int) -> None:
        with self._cv:
            self._epoch = epoch
            self._cv.notify_all()

    # -------------------------------------------------------------- client side

    def submit(self, req: Request) -> None:
        if not req.prompt_ids:
            raise ValueError("empty prompt")
        if len(req.prompt_ids) + req.max_new_tokens > self.settings.max_context:
            raise ValueError(f"prompt ({len(req.prompt_ids)}) + max_new_tokens "
                             f"({req.max_new_tokens}) exceeds {self.settings.max_context}")
        with self._cv:
            if req.id in self._requests:
                raise KeyError(f"request {req.id} is already running")
            req.submitted_at = self._clock()
            self._requests[req.id] = req
            self._waiting.append(req)
            self._cv.notify_all()

    def cancel(self, request_id: str) -> None:
        released = []
        with self._cv:
            r = self._requests.get(request_id)
            if r is None or r.state is State.FINISHED:
                return
            if r.state is State.WAITING:
                self._waiting.remove(r)
                self._finish(r, "cancelled")
            elif self._busy[r.group] is None:   # not in the pipeline right now
                self._finish(r, "cancelled")
                released.append(r.id)
            else:
                r.cancelled = True              # finished when its tokens come back
        if released:
            self._release(released)

    # -------------------------------------------------------------- pipeline side

    def on_tokens(self, result: pb.TokenResult) -> pb.Ack:
        released = []
        with self._cv:
            if result.epoch != self._epoch:
                return pb.Ack(accepted=False, current_epoch=self._epoch, reason="stale epoch")
            entry = self._inflight.pop(result.batch_id, None)
            if entry is None:
                return pb.Ack(accepted=False, current_epoch=self._epoch,
                              reason="unknown or duplicate batch")
            group, expected = entry
            self._busy[group] = None
            now = self._clock()
            answered = set()
            for t in result.tokens:
                r = self._requests.get(t.request_id)
                # Accept exactly the next step of a running request: (request, step) dedup.
                if (r is None or r.state is not State.RUNNING
                        or expected.get(t.request_id) != t.step or t.step != len(r.generated)):
                    continue
                answered.add(r.id)
                r.generated.append(t.token_id)
                self.stats["tokens"] += 1
                if r.first_token_at is None:
                    r.first_token_at = now
                reason = ("eos" if t.token_id in self.eos_ids
                          else "length" if len(r.generated) >= r.max_new_tokens
                          else "cancelled" if r.cancelled else "")
                r.events.put(pb.TokenEvent(request_id=r.id, step=len(r.generated),
                                           token_id=t.token_id, finished=bool(reason),
                                           finish_reason=reason))
                if reason:
                    self._finish(r, reason, notify_client=False)
                    released.append(r.id)
            for rid in set(expected) - answered:
                r = self._requests.get(rid)
                if r is not None and r.state is State.RUNNING:
                    log.error("batch %d returned no token for %s", result.batch_id, rid)
                    self._finish(r, "error", error="pipeline returned no token")
                    released.append(rid)
            self._cv.notify_all()
        if released:
            self._release(released)
        return pb.Ack(accepted=True, current_epoch=self._epoch)

    # -------------------------------------------------------------- internals

    def _finish(self, r: Request, reason: str, error: str = "", notify_client=True) -> None:
        r.state = State.FINISHED
        r.finish_reason = reason
        r.finished_at = self._clock()
        if r.group is not None and r.id in self._groups[r.group]:
            self._groups[r.group].remove(r.id)
        self._requests.pop(r.id, None)
        self.stats["finished"] += 1
        if notify_client:  # step 0: this event carries no token
            r.events.put(pb.TokenEvent(request_id=r.id, step=0, finished=True,
                                       finish_reason=reason, error=error))

    def _admit(self, idle: list[int]) -> None:
        """Move waiting requests into idle groups, keeping group sizes balanced."""
        s = self.settings
        active = sum(len(g) for g in self._groups)
        target = max(1, math.ceil((active + len(self._waiting)) / s.microbatches))
        for g in sorted(idle, key=lambda g: len(self._groups[g])):
            budget = s.max_batch_tokens - len(self._groups[g])
            while self._waiting and len(self._groups[g]) < min(s.max_batch_requests, target):
                r = self._waiting[0]
                need = len(r.prompt_ids)
                if need > budget and self._groups[g]:
                    break  # an oversized prompt still gets a group of its own
                self._waiting.popleft()
                r.state, r.group = State.RUNNING, g
                self._groups[g].append(r.id)
                budget -= need

    def _build(self, group: int) -> pb.ForwardBatch:
        slots, tokens, expected = [], [], {}
        for rid in self._groups[group]:
            r = self._requests[rid]
            n = len(r.generated)
            if n == 0:
                slot = pb.RequestSlot(request_id=rid, step=0, num_tokens=len(r.prompt_ids),
                                      kv_length=0)
                tokens += r.prompt_ids
            else:
                slot = pb.RequestSlot(request_id=rid, step=n, num_tokens=1,
                                      kv_length=len(r.prompt_ids) + n - 1)
                tokens.append(r.generated[-1])
            slots.append(slot)
            expected[rid] = slot.step
        batch_id = next(self._batch_ids)
        self._inflight[batch_id] = (group, expected)
        self._busy[group] = batch_id
        self.stats["batches"] += 1
        return pb.ForwardBatch(epoch=self._epoch, batch_id=batch_id, slots=slots,
                               token_ids=tensor_codec.encode(np.asarray(tokens, dtype=np.int64)))

    def _ready_batches(self) -> list[pb.ForwardBatch]:
        if not self._epoch:
            return []
        idle = [g for g, b in enumerate(self._busy) if b is None]
        if not idle:
            return []
        if self._waiting:
            self._admit(idle)
        return [self._build(g) for g in idle if self._groups[g]]

    def _loop(self) -> None:
        while True:
            with self._cv:
                batches = self._ready_batches()
                while not batches and not self._stop:
                    self._cv.wait(timeout=0.5)
                    batches = self._ready_batches()
                if self._stop:
                    return
            for batch in batches:
                if not self._send(batch):
                    self._fail_batch(batch, "first stage did not accept the batch")

    def _fail_batch(self, batch: pb.ForwardBatch, error: str) -> None:
        """Phase 1 has no recovery: requests in a lost batch fail explicitly."""
        released = []
        with self._cv:
            entry = self._inflight.pop(batch.batch_id, None)
            if entry is None:
                return
            group, expected = entry
            self._busy[group] = None
            for rid in expected:
                r = self._requests.get(rid)
                if r is not None:
                    self._finish(r, "error", error=error)
                    released.append(rid)
            self._cv.notify_all()
        log.error("batch %d failed: %s", batch.batch_id, error)
        if released:
            self._release(released)
