"""A stage's Reconfigure and fencing rules, without networking."""

import time

import pytest

torch = pytest.importorskip("torch")

from relaylm import tensor_codec  # noqa: E402
from relaylm.model.qwen2 import Slot, StageModel  # noqa: E402
from relaylm.rpc import relaylm_pb2 as pb  # noqa: E402
from relaylm.stage.runtime import StageRuntime  # noqa: E402


@pytest.fixture
def loader(tiny_ckpt):
    calls = []

    def load(a, b):
        calls.append((a, b))
        return StageModel.load(tiny_ckpt, a, b, "cpu")

    load.calls = calls
    return load


@pytest.fixture
def make_runtime():
    made = []

    def make(model=None, loader=None, worker_id="w"):
        rt = StageRuntime(worker_id, model, loader)
        rt.start()
        made.append(rt)
        return rt

    yield make
    for rt in made:
        rt.stop()


def reconf(epoch, layers=(0, 2), first=True, last=False, worker_id="w"):
    return pb.ReconfigureRequest(epoch=epoch, worker_id=worker_id, role="stage",
                                 layer_start=layers[0], layer_end=layers[1],
                                 is_first=first, is_last=last, next_hop="localhost:1",
                                 coordinator="localhost:2")


def test_epoch_must_strictly_increase(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    assert rt.reconfigure(reconf(2)).accepted and rt.epoch == 2
    assert not rt.reconfigure(reconf(2)).accepted
    assert not rt.reconfigure(reconf(1)).accepted
    assert rt.reconfigure(reconf(5)).accepted and rt.epoch == 5


def test_batches_of_other_epochs_are_refused(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    rt.reconfigure(reconf(3))
    for epoch in (1, 2, 4):
        ack = rt.forward(pb.ForwardBatch(epoch=epoch, batch_id=1))
        assert not ack.accepted and ack.current_epoch == 3
    assert rt.stats["stale_rejected"] == 3


def test_new_epoch_drops_the_kv_cache(make_runtime, loader):
    model = loader(0, 2)
    model.forward([Slot("a", 0, 3, 0)], token_ids=torch.tensor([1, 2, 3]))
    assert len(model.cache) == 1
    rt = make_runtime(model)
    assert rt.reconfigure(reconf(1)).accepted
    assert len(model.cache) == 0


def test_spare_loads_the_layers_it_is_given(make_runtime, loader):
    rt = make_runtime(None, loader)
    ack = rt.reconfigure(reconf(1, layers=(2, 4), first=False))
    assert ack.accepted and loader.calls == [(2, 4)]
    assert (rt.model.layer_start, rt.model.layer_end) == (2, 4)
    # Same range again: no reload. A different range: reload.
    rt.reconfigure(reconf(2, layers=(2, 4), first=False))
    rt.reconfigure(reconf(3, layers=(4, 6), first=False, last=True))
    assert loader.calls == [(2, 4), (4, 6)] and rt.model.is_last


def test_worker_without_loader_keeps_its_range(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    ack = rt.reconfigure(reconf(1, layers=(2, 4), first=False))
    assert not ack.accepted and "holds layers [0, 2)" in ack.reason
    assert not make_runtime(None).reconfigure(reconf(1)).accepted


def test_reconfigure_meant_for_another_worker_is_refused(make_runtime, loader):
    rt = make_runtime(loader(0, 2), worker_id="stage0")
    assert not rt.reconfigure(reconf(1, worker_id="stage1")).accepted


def test_fenced_worker_refuses_everything(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    rt.reconfigure(reconf(1))
    rt.fence()
    assert not rt.forward(pb.ForwardBatch(epoch=1, batch_id=1)).accepted
    assert not rt.reconfigure(reconf(7)).accepted


def test_batches_queued_before_a_reconfigure_are_skipped(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    rt.reconfigure(reconf(1))
    batch = pb.ForwardBatch(epoch=1, batch_id=1, slots=[pb.RequestSlot(
        request_id="a", step=0, num_tokens=2, kv_length=0)],
        token_ids=tensor_codec.encode(torch.tensor([1, 2])))
    rt._announced = 2                 # what reconfigure() does before it queues epoch 2
    rt._work.put(("forward", batch))  # an epoch-1 batch still in the queue
    deadline = time.time() + 2
    while rt.stats["stale_dropped"] == 0 and time.time() < deadline:
        time.sleep(0.01)
    assert rt.stats["stale_dropped"] == 1 and rt.stats["batches"] == 0
    assert not rt.forward(batch).accepted    # and new arrivals of epoch 1 are refused
