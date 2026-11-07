"""Scheduler logic with a fake pipeline: batching, groups, dedup, finishing, cancellation."""

import threading
import time

import pytest

from relaylm import tensor_codec
from relaylm.coordinator.scheduler import Request, Scheduler, SchedulerSettings
from relaylm.rpc import relaylm_pb2 as pb

EOS = 0


class FakePipeline:
    """Records batches; tests answer them by hand."""

    def __init__(self, accept=True):
        self.batches: list[pb.ForwardBatch] = []
        self.released: list[str] = []
        self.accept = accept
        self.cv = threading.Condition()

    def send(self, batch):
        with self.cv:
            self.batches.append(batch)
            self.cv.notify_all()
        return self.accept

    def release(self, ids):
        self.released += ids

    def wait_batches(self, n, timeout=2.0):
        with self.cv:
            assert self.cv.wait_for(lambda: len(self.batches) >= n, timeout), \
                f"expected {n} batches, got {len(self.batches)}"
            return self.batches[:n]


def make(microbatches=1, max_requests=8, max_tokens=4096, accept=True):
    pipe = FakePipeline(accept)
    s = Scheduler(SchedulerSettings(microbatches, max_requests, max_tokens, 4, 1000),
                  {EOS}, pipe.send, pipe.release)
    s.set_epoch(1)
    s.start()
    return s, pipe


def answer(s, batch, tokens: dict):
    return s.on_tokens(pb.TokenResult(
        epoch=batch.epoch, batch_id=batch.batch_id,
        tokens=[pb.TokenOut(request_id=sl.request_id, step=sl.step,
                            token_id=tokens[sl.request_id]) for sl in batch.slots]))


def events(req):
    out = []
    while not req.events.empty():
        out.append(req.events.get())
    return out


@pytest.fixture
def stop_after():
    started = []
    yield started.append
    for s in started:
        s.stop()


def test_prefill_then_decode_slots(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5, 6, 7], max_new_tokens=3)
    s.submit(r)
    b1 = pipe.wait_batches(1)[0]
    assert [(x.step, x.num_tokens, x.kv_length) for x in b1.slots] == [(0, 3, 0)]
    assert tensor_codec.decode_numpy(b1.token_ids).tolist() == [5, 6, 7]
    answer(s, b1, {"a": 42})
    b2 = pipe.wait_batches(2)[1]
    assert [(x.step, x.num_tokens, x.kv_length) for x in b2.slots] == [(1, 1, 3)]
    assert tensor_codec.decode_numpy(b2.token_ids).tolist() == [42]


def test_finishes_at_max_new_tokens_and_releases(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=2)
    s.submit(r)
    answer(s, pipe.wait_batches(1)[0], {"a": 9})
    answer(s, pipe.wait_batches(2)[1], {"a": 8})
    evs = events(r)
    assert [(e.step, e.token_id, e.finished) for e in evs] == [(1, 9, False), (2, 8, True)]
    assert evs[-1].finish_reason == "length"
    assert pipe.released == ["a"]


def test_eos_finishes(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=10)
    s.submit(r)
    answer(s, pipe.wait_batches(1)[0], {"a": EOS})
    assert events(r)[-1].finish_reason == "eos"


def test_continuous_batching_admits_new_request_mid_flight(stop_after):
    s, pipe = make()
    stop_after(s)
    s.submit(Request("a", [1, 2], max_new_tokens=4))
    b1 = pipe.wait_batches(1)[0]
    s.submit(Request("b", [3, 4, 5], max_new_tokens=4))   # arrives while a is in flight
    time.sleep(0.05)
    assert len(pipe.batches) == 1                          # group busy: b waits
    answer(s, b1, {"a": 10})
    b2 = pipe.wait_batches(2)[1]
    assert [(x.request_id, x.step, x.num_tokens) for x in b2.slots] == [("a", 1, 1), ("b", 0, 3)]
    assert tensor_codec.decode_numpy(b2.token_ids).tolist() == [10, 3, 4, 5]


def test_requests_spread_over_groups(stop_after):
    s, pipe = make(microbatches=3)
    stop_after(s)
    for i in range(6):
        s.submit(Request(f"r{i}", [i + 1], max_new_tokens=4))
    batches = pipe.wait_batches(3)
    sizes = sorted(len(b.slots) for b in batches)
    assert sum(sizes) >= 3 and max(sizes) <= 2 + 1


def test_duplicate_and_stale_results_are_ignored(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=5)
    s.submit(r)
    b1 = pipe.wait_batches(1)[0]
    assert answer(s, b1, {"a": 9}).accepted
    assert not answer(s, b1, {"a": 9}).accepted            # same batch again
    stale = pb.TokenResult(epoch=0, batch_id=b1.batch_id)
    assert not s.on_tokens(stale).accepted
    assert [e.token_id for e in events(r)] == [9]          # delivered exactly once


def test_cancel_waiting_and_running(stop_after):
    s, pipe = make(max_requests=1)
    stop_after(s)
    a, b = Request("a", [1], max_new_tokens=5), Request("b", [2], max_new_tokens=5)
    s.submit(a)
    b1 = pipe.wait_batches(1)[0]
    s.submit(b)
    s.cancel("b")                                          # still waiting
    assert events(b)[-1].finish_reason == "cancelled"
    s.cancel("a")                                          # in flight: finishes on return
    answer(s, b1, {"a": 7})
    assert events(a)[-1].finish_reason == "cancelled"
    assert pipe.released == ["a"]


def test_refused_batch_fails_requests_explicitly(stop_after):
    s, pipe = make(accept=False)
    stop_after(s)
    r = Request("a", [1], max_new_tokens=3)
    s.submit(r)
    pipe.wait_batches(1)
    deadline = time.time() + 2
    while r.events.empty() and time.time() < deadline:
        time.sleep(0.01)
    ev = r.events.get_nowait()
    assert ev.finished and ev.finish_reason == "error" and ev.error


def test_rejects_too_long_and_duplicate(stop_after):
    s, pipe = make()
    stop_after(s)
    with pytest.raises(ValueError):
        s.submit(Request("x", list(range(999)), max_new_tokens=10))
    s.submit(Request("a", [1], max_new_tokens=3))
    with pytest.raises(KeyError):
        s.submit(Request("a", [1], max_new_tokens=3))


def test_nothing_sent_before_pipeline_configured():
    pipe = FakePipeline()
    s = Scheduler(SchedulerSettings(1, 8, 4096, 4, 1000), {EOS}, pipe.send, pipe.release)
    s.start()
    try:
        s.submit(Request("a", [1], max_new_tokens=3))
        time.sleep(0.1)
        assert pipe.batches == []
        s.set_epoch(1)
        assert pipe.wait_batches(1)[0].epoch == 1
    finally:
        s.stop()
