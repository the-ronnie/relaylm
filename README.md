# RelayLM

**A pipeline-parallel LLM inference service that keeps streaming when its processes are killed.**

RelayLM splits one decoder-only model across 3–4 GPU workers, on one node or two. `kill -9` a stage, freeze one and wake it up later, or kill the coordinator: every client still gets each token exactly once, in order, and the same text a single process would have produced. The layer loop, KV cache, batching and all the fault-tolerance logic are our own; there are no serving or consensus libraries underneath.

Distributed Systems major project, Project 55 (Team 60): Rohan Agarwal, Aman Uniyal. Full write-up: [report (PDF, 19 pages)](docs/RelayLM_report.pdf).

## Results

Measured with Qwen2.5-1.5B on 11 GB GPUs (RTX 2080 Ti unless noted). Every number comes from the CSV and JSON files in [`results/`](results/); all tables are in [`results/plots/summary.md`](results/plots/summary.md).

| What we did | What happened |
| --- | --- |
| `kill -9` a serving worker, 172 times (E1, E2, E5n) | All 1,162 responses exact, no request lost |
| `kill -9` the coordinator with 20 streams open (Phase 3 gate, both GPU types) | All 20 resumed from the write-ahead log and finished exact, nothing recomputed; longest gap 6.5–6.9 s |
| Froze a stage for 0.5–4 s, 21 times (E3) | All exact. Past the 2.5 s lease the stage is replaced, so the stall stops at 3.0–3.5 s however long the pause |
| Dropped up to 10% of pipeline messages (E3) | All exact. Lost work is resent, at a large cost in throughput (77 to 10–15 tokens/s) |
| Dropped 70% of heartbeats (E3) | 45 false failures and no wrong token, but 3 of 4 requests gave up with an explicit error after ten recoveries |
| Killed a stage whose standby was on another node (E5n) | 24 of 24 exact, median stall 3.3 s |
| Ran 3 stages with 4 micro-batches in flight (E4) | 116 tokens/s, 2.3× one stage on one GPU (51). With 3 micro-batches, continuous batching gives 110 and static batching 91 |
| Placed layers by GPU type (E6) | **No gain.** Stages are CPU-bound, so no split beat run-to-run noise |

"Exact" means token for token: against single-process greedy decoding, or in E2 against the same run without a fault. The conditions are in [Scope and limitations](#scope-and-limitations).

How long a client waits depends on what the replacement already has:

![Client stall and tokens recomputed after kill -9, by recovery strategy](results/plots/e1_recovery.png)

A replays the request, B restarts the stage from its checkpoint on disk, C promotes a hot standby. About 2.5 s of C's stall is the lease running out; the recovery itself takes about half a second (up to 1.8 s with 4096-token prompts) and doesn't grow with the tokens already generated:

![Recovery time after detection, by prompt length and tokens generated](results/plots/e2_stall.png)

## Architecture

```mermaid
flowchart TB
    client(["Clients"]) <-->|"prompts, token streams"| coord["<b>Coordinator</b><br/>scheduler, leases, epochs"]
    coord <--> wal[("Write-ahead log")]
    coord <-->|"micro-batches to stage 0, tokens from stage 2"| pipe
    subgraph pipe["Pipeline"]
        direction LR
        s0["<b>Stage 0</b><br/>layers 0-9"] -->|"activations"| s1["<b>Stage 1</b><br/>layers 10-18"] -->|"activations"| s2["<b>Stage 2</b><br/>layers 19-27"]
    end
    pipe -.->|"KV checkpoints"| standby["<b>Hot standby</b><br/>all 28 layers, serves nothing"]
```

The coordinator, the three stages and the standby are separate processes that talk gRPC; each stage and the standby has its own GPU. Two ideas do most of the work:

- **Leases detect, epochs protect.** A lease that runs out only starts a recovery. What keeps output correct is the epoch on every pipeline message: after a recovery, every receiver refuses older ones. A wrongly suspected or paused stage costs time, never a wrong token.
- **Recompute exactly, then deduplicate.** The KV cache is rebuilt by the same operations in the same order as the first time, so recomputed tokens must match the ones already sent. They are compared, dropped, and the stream goes on.

## Quick start (no GPU needed)

You need conda. This installs Python 3.12 and CPU PyTorch in an environment called `relaylm`:

```bash
git clone https://github.com/the-ronnie/relaylm.git && cd relaylm
scripts/setup_env.sh cpu
conda activate relaylm
python -m pytest -q        # all tests, on a tiny random model
```

Then watch it survive. The demo streams one long answer, kills a stage at token 20 and the coordinator at token 60, and checks the text against a fault-free run. The first run downloads Qwen2.5-0.5B from Hugging Face (about 2 GB of fp32 weights across the stages, and as much again for the standby):

```bash
python scripts/demo.py --config configs/local.toml --strategy C --kill stage1 --at 20 --kill coordinator --at 60
```

With four GPUs, leave out `--config` and `--strategy` to run it on Qwen2.5-1.5B (6.2 GB in fp32).

To break things by hand, start a cluster and send it faults while a client streams:

```bash
# terminal 1: coordinator, 3 stages and a standby, with a restart supervisor
python -m relaylm.launch --config configs/local.toml --strategy C --restart --wal logs/manual/c.wal --log-dir logs/manual

# terminal 2, once the launcher says the cluster is ready
python -m relaylm.client --prompt "The capital of France is" --max-new-tokens 200

# terminal 3, while it streams
python -m relaylm.faults --log-dir logs/manual kill stage1                # kill -9
python -m relaylm.faults --log-dir logs/manual pause stage2 --seconds 4   # SIGSTOP, then SIGCONT
```

`kill coordinator` works too: the launcher restarts it from its log. This small client doesn't reconnect by itself, though; use `generate(..., resume=True)` from `relaylm.client`, as the demo does.

## How recovery works

1. **Detect.** The coordinator starts a recovery when a stage's lease (measured on the coordinator's clock, plus a safety margin) runs out, when a stage comes back as a new process incarnation, when the first stage refuses the coordinator's own send, or when a micro-batch gets no result within `step_timeout_s`.
2. **Fence.** It stops scheduling and refuses every result of the current epoch.
3. **Replace.** The failed stage's layer range goes to a replacement, chosen by the recovery strategy (below). With no candidate, it waits. A stage that can't be reached when the new epoch is sent out is replaced the same way at once, without waiting for its lease (safe even if it is alive: it never gets the new epoch).
4. **Pick restore points.** For each running request, the longest KV prefix every stage of the new pipeline can provide. A surviving stage holds everything it has applied; the replacement holds whatever it has checkpointed for that layer range, so the coordinator asks it first.
5. **Reconfigure.** Every stage gets a new, strictly greater epoch. Survivors cut their KV cache to the restore points, the replacement fills its cache from its checkpoints, and from then on everyone accepts only that epoch's batches.
6. **Replay.** Every running request recomputes the steps after its restore point, one step at a time, so the numbers come out exactly as before. Recomputed tokens the client already has are checked and dropped, so each token reaches the client once and in order.

The strategies differ only in what the replacement has (`[recovery] strategy`, or `--strategy`):

| Strategy | Replacement | Its KV | Cost after a failure |
| --- | --- | --- | --- |
| A, replay | the restarted stage or the standby | nothing | every generated token replayed |
| B, checkpoint and restart | the same stage, restarted on its GPU by the launcher | its own checkpoints on local disk, written every k steps | process start and weight load, then fewer than k + 1 steps replayed |
| C, hot standby | the standby, which preloads every layer | checkpoints every stage streams to its host RAM every k steps | fewer than k + 1 steps replayed, nothing loaded |

With C, after the standby is promoted, the next live worker that serves nothing (the crashed stage, once the launcher has restarted it) becomes the new standby. Arming it is a reconfiguration that keeps all KV: only the micro-batches in flight are computed again.

A paused stage that resumes after being replaced (a zombie) is harmless: its messages carry the old epoch and are refused (by stages, the coordinator and the standby's checkpoint store alike), and its heartbeats are rejected, so it exits (code 3). Run the launcher with `--restart` to bring exited workers back.

## Durability and lost messages

- **Coordinator restart.** With a write-ahead log (`--wal path` or `[coordinator] wal`), every epoch is logged before it is sent, every request before its stream starts, and every token before a client sees it (one fsync per batch of results). A restarted coordinator reads the log, waits one full lease so every live worker has re-registered, then recovers from the last installed pipeline: stages still running the same process keep their KV, so requests continue where they were. Clients reconnect with their request id and `resume_from_step` (`generate(..., resume=True)`) and get exactly the tokens they are missing. The launcher restarts a coordinator that has a log.
- **Lost or delayed messages.** gRPC runs over TCP, so loss only comes from the delay/drop proxy (`[proxy]` section, started by the launcher). A micro-batch with no result after `timing.retry_after_s` is sent again with the same epoch and batch id. A stage that already applied it cuts its KV back and computes it again (same inputs, same outputs), so a loss further down the pipeline is repaired too; the coordinator accepts one result per batch and per (request, step).

## Scope and limitations

- **Exactness.** The guarantee covers fp32 activations (`[model] wire_dtype = "float32"`, the default). fp16 activations halve the traffic between stages, but rounding on the wire can flip a greedy choice: 96/96 exact on one node (E5), but 31 of 32 requests exact in each of the six two-node runs (186/192, 98.8% of tokens matching; E5n). No recovery changed a token in any run.
- **Backpressure** is the fixed window of micro-batches in flight (`[scheduler] microbatches`, default one per stage). Credit-based flow control (tier 3 in the plan) is not implemented: `GrantCredit` in the protocol returns UNIMPLEMENTED, and the queue of requests waiting to be scheduled has no size limit. The coordinator does cap open client streams (`[coordinator] max_client_streams`, default 64) and refuses more with RESOURCE_EXHAUSTED, because each stream holds a server thread and enough of them would starve the workers' heartbeats.
- **Placement.** Each config fixes the stages' layer ranges. GPU-aware placement (`relaylm/placement.py`, `scripts/profile_layers.py`) is an offline tool used by E6; the launcher does not call it. In E6 no split beat the run-to-run spread, so the efficiency goal is met by continuous batching (2.3× in E4) but not by placement.
- **Models.** Qwen2 architecture only (Qwen2.5-0.5B and 1.5B). TinyLlama (tier 3) was dropped.
- **Coverage.** Every fault-injection run used GPUs of one type: all four GPUs of one node, or two RTX 2080 Ti nodes (E5n). Mixed GPUs ran only in E6, without faults or a standby. The Phase 2 gate ran on Qwen2.5-0.5B, the Phase 3 gate and E1–E6 on 1.5B. The E3 drop/delay and heartbeat-loss sweeps, the E4 open-loop sweep and E4 one-at-a-time ran once; the other experiments repeat each setting two to six times.
- **Baselines.** E4's "1 stage" baseline is RelayLM with a single stage, still behind the coordinator and gRPC, not a bare HF process.

## Reproducing the results

```bash
python -m relaylm.bench --requests 48 --max-new-tokens 64                 # load test against a running cluster
python scripts/phase1_gate.py --config configs/local.toml                 # golden match + micro-batch speedup
python scripts/phase2_gate.py --config configs/local.toml                 # kill -9, short pause, zombie
python scripts/phase3_gate.py --config configs/qwen1.5b.toml              # strategies A/B/C, coordinator kill, proxy
python scripts/experiments.py e1 --config configs/qwen1.5b.toml           # e1 to e5, CSVs in results/experiments/
python scripts/plots.py                                                   # figures + summary.md in results/plots/
```

`configs/local.toml` loads Qwen2.5-0.5B; `configs/qwen1.5b.toml` loads Qwen2.5-1.5B, the model for the final runs.

### On Ada

Ada is IIIT Hyderabad's SLURM cluster, where every GPU result here was measured. Set up on the login node:

```bash
git clone https://github.com/the-ronnie/relaylm.git ~/relaylm && cd ~/relaylm
source ~/miniforge3/etc/profile.d/conda.sh
PIP_NO_CACHE_DIR=1 scripts/setup_env.sh cu118
# "NoWritablePkgsDirError": your ~/.condarc points pkgs_dirs at a node-local path;
# prefix the command above with CONDA_PKGS_DIRS=$HOME/miniforge3/pkgs
source scripts/ada_env.sh                 # every new shell: env, model cache, job ports
```

Compute nodes don't mount `/share1` and can't reach the login node, but they do have internet: jobs download model weights into the node's local `/scratch/$USER/hf_cache` on first use.

```bash
mkdir -p logs/slurm
sbatch --constraint=2080ti slurm/check_gpu.sbatch      # env check + golden outputs, RTX 2080 Ti
sbatch --nodelist=gnode017 slurm/check_gpu.sbatch      # same on a GTX 1080 Ti node (these carry no tag)
sbatch slurm/one_node.sbatch                           # cluster starts and heartbeats (Phase 0 gate)
sbatch --constraint=2080ti slurm/phase1_gate.sbatch    # Phase 1 gate on one 4-GPU node
sbatch --constraint=2080ti slurm/phase2_gate.sbatch    # Phase 2 gate (add --seed N to vary faults)
sbatch --constraint=2080ti slurm/phase3_gate.sbatch    # Phase 3 gate on Qwen2.5-1.5B
sbatch --constraint=2080ti slurm/experiment.sbatch e1  # one experiment (e1 to e5) per job
slurm/twonode.sh e5n --trials 3                        # E5n over two nodes (two jobs, RTX 2080 Ti)
HEAD_OPTS=--nodelist=gnode017 slurm/twonode.sh e6      # E6: GTX 1080 Ti node + RTX 2080 Ti node
sbatch --constraint=2080ti slurm/demo.sbatch           # the demo, output in the job log
python scripts/compare_golden.py golden/Qwen--Qwen2.5-0.5B/{gtx-1080-ti,rtx-2080-ti}.jsonl
```

## Layout

| Path | What |
| --- | --- |
| `proto/relaylm/rpc/relaylm.proto` | Wire protocol; regenerate code with `scripts/gen_proto.sh` |
| `relaylm/rpc/` | Generated gRPC code (committed) |
| `relaylm/config.py` | Cluster config from TOML (`configs/`) |
| `relaylm/tensor_codec.py` | Tensors as raw bytes + dtype + shape |
| `relaylm/model/` | Our Qwen2 layer loop (`qwen2.py`), KV cache, weight loading |
| `relaylm/coordinator/` | Coordinator: membership and leases, failure detection and recovery (`server.py`), scheduler with replay and retries, write-ahead log (`wal.py`) |
| `relaylm/stage/` | Stage and standby workers; `runtime.py` is a stage's data path, `checkpoints.py` the KV checkpoint stores (RAM and disk) |
| `relaylm/proxy.py` | Delay/drop proxy for lost-message experiments |
| `relaylm/client.py`, `relaylm/bench.py` | Streaming client and load generator |
| `relaylm/launch.py` | Start every process from one config (`Cluster` class), optional restart supervisor; `--local-only` starts just this machine's share |
| `relaylm/twonode.py` | One cluster over two machines: the tail agent and the head's handle on it |
| `relaylm/placement.py`, `scripts/profile_layers.py` | E6: per-node stage-time profile and the cost-model layer split |
| `relaylm/faults.py` | kill -9 and SIGSTOP/SIGCONT, seeded fault plans |
| `scripts/phase1_gate.py` … `scripts/phase3_gate.py` | Phase gates |
| `relaylm/reference.py`, `scripts/make_golden.py` | Single-process reference and golden outputs |
| `relaylm/correctness.py`, `scripts/compare_golden.py` | Token-by-token comparison |
| `scripts/check_env.py` | GPU, PyTorch and determinism check |
| `slurm/` | Ada job scripts |
| `golden/` | Golden outputs per model and GPU type |

## Project history

Phases 1 to 3 each ended with a scripted gate that passed on both GPU types; the results are in `results/phase1/` to `results/phase3/`.

| Phase | What it added | Done (2026) |
| --- | --- | --- |
| 0, setup | Protocol, environment, golden outputs from a single-process reference | Nov 7 |
| 1, pipeline | Own Qwen2 layer loop over 3 stage processes, continuous batching, streaming client | Nov 7 |
| 2, fault tolerance | Leases, epoch fencing, recovery by replay (A), fault scripts | Nov 8 |
| 3, strategies and durability | Checkpoints (B), hot standby (C), write-ahead log, stream resume, delay/drop proxy | Nov 8 |
| 4, experiments | E1–E5 on one node; E5n (two nodes) and E6 (mixed GPUs) as two-job runs | Nov 8, Nov 19 |
| 5, report and demo | Report and live demo; a last audit fixed latent bugs that no run had hit | Nov 8, audit Dec 1 |

- [Report (PDF)](docs/RelayLM_report.pdf): design, guarantees, failure model, results, the bugs testing found, limitations
- [Experiment results](results/plots/summary.md): every table, with the figures beside it
- [Checklist](CHECKLIST.md): tasks, gates and findings, phase by phase
- [Project plan](docs/PLAN.md): the scope review the project started from, with its corrections and risks
