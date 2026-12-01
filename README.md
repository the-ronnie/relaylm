# RelayLM

A fault-tolerant pipeline-parallel LLM inference service. Distributed Systems major project, Project 55 (Team 60): Rohan Agarwal, Aman Uniyal.

RelayLM splits one decoder-only model across 3–4 GPU workers, on one node or two, and keeps serving when a stage crashes, a stage pauses and later resumes, or the coordinator restarts. Output stays exactly-once and in order. With fp32 activations between stages (the default), it matches single-process greedy decoding token for token: guaranteed one request at a time on one GPU type, and exact in every batched and mixed-GPU run we did as well. fp16 activations can change a token (see [Scope and limitations](#scope-and-limitations)).

## Docs

- [Project plan and scope review](docs/PLAN.md): corrections to the scope report, revised scope tiers, timeline, experiments, risks
- [Checklist](CHECKLIST.md): phase-by-phase tasks and gates
- [Report (PDF)](docs/RelayLM_report.pdf): design, guarantees, failure model, results and limitations; the [live version](https://claude.ai/artifact/CRkz8JZqSrAAfw47eZ7s3U) may be newer than this export (Dec 1)
- [Experiment results](results/plots/summary.md): every table from the experiment CSVs, figures beside it

## Status

- Phase 0 (setup): done Nov 7. Two-node runs need no booking: they run as two jobs (Nov 19).
- Phase 1 (pipeline baseline): done Nov 7. Our own Qwen2 layer loop split across 3 stage processes over gRPC, continuous batching over several micro-batches in flight, streaming client.
- Phase 2 (fault-tolerance core): leases, epoch fencing, strategy A recovery (replay), fault scripts. Gate passed Nov 8 on RTX 2080 Ti and GTX 1080 Ti with Qwen2.5-0.5B (`results/phase2/`).
- Phase 3 (recovery strategies and durability): strategies B and C, write-ahead log with coordinator restart and stream resume, delay/drop proxy with micro-batch retries, Qwen2.5-1.5B. Gate passed Nov 8 on RTX 2080 Ti and GTX 1080 Ti (`results/phase3/`).
- Phase 4 (experiments): E1–E5 done Nov 8 on RTX 2080 Ti, every response exact under every fault (`results/experiments/`, figures and tables in `results/plots/`). E5n (network cost and failover across two nodes) and E6 (placement on mixed GPUs) done Nov 19 as two-job runs: the network cost nothing measurable, and no layer split beat the run-to-run spread, since stages are CPU-bound.
- Phase 5 (report and demo): done Nov 8, updated Nov 19 with E5n and E6. Demo verified on Ada (`slurm/demo.sbatch`); report in `docs/RelayLM_report.pdf`.

## Scope and limitations

- **Exactness.** The guarantee covers fp32 activations (`[model] wire_dtype = "float32"`, the default). fp16 activations halve the traffic between stages, but rounding on the wire can flip a greedy choice: 96/96 exact on one node (E5), but 31 of 32 requests exact in each of the six two-node runs (186/192, 98.8% of tokens matching; E5n). No recovery changed a token in any run.
- **Backpressure** is the fixed window of micro-batches in flight (`[scheduler] microbatches`, default one per stage). Credit-based flow control (tier 3 in the plan) is not implemented: `GrantCredit` in the protocol returns UNIMPLEMENTED, and the queue of requests waiting to be scheduled has no size limit. The coordinator does cap open client streams (`[coordinator] max_client_streams`, default 64) and refuses more with RESOURCE_EXHAUSTED, because each stream holds a server thread and enough of them would starve the workers' heartbeats.
- **Placement.** Each config fixes the stages' layer ranges. GPU-aware placement (`relaylm/placement.py`, `scripts/profile_layers.py`) is an offline tool used by E6; the launcher does not call it. In E6 no split beat the run-to-run spread, so the efficiency goal is met by continuous batching (2.3× in E4) but not by placement.
- **Models.** Qwen2 architecture only (Qwen2.5-0.5B and 1.5B). TinyLlama (tier 3) was dropped.
- **Coverage.** Every fault-injection run used GPUs of one type: all four GPUs of one node, or two RTX 2080 Ti nodes (E5n). Mixed GPUs ran only in E6, without faults or a standby. The Phase 2 gate ran on Qwen2.5-0.5B, the Phase 3 gate and E1–E6 on 1.5B. The E3 drop/delay and heartbeat-loss sweeps, the E4 open-loop sweep and E4 one-at-a-time ran once; the other experiments repeat each setting two to six times.
- **Baselines.** E4's "1 stage" baseline is RelayLM with a single stage, still behind the coordinator and gRPC, not a bare HF process.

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

## Setup

Laptop (CPU only):

```bash
source ~/miniforge3/etc/profile.d/conda.sh
scripts/setup_env.sh cpu
conda activate relaylm
```

Ada (run on the login node, which has internet):

```bash
git clone git@github.com:the-ronnie/relaylm.git ~/relaylm && cd ~/relaylm
source ~/miniforge3/etc/profile.d/conda.sh
PIP_NO_CACHE_DIR=1 scripts/setup_env.sh cu118
# "NoWritablePkgsDirError": your ~/.condarc points pkgs_dirs at a node-local path;
# prefix the command above with CONDA_PKGS_DIRS=$HOME/miniforge3/pkgs
source scripts/ada_env.sh                 # every new shell: env, model cache, job ports
```

Compute nodes don't mount `/share1` and can't reach the login node, but they do have internet: jobs download model weights into the node's local `/scratch/$USER/hf_cache` on first use.

## Run

```bash
python -m pytest -q                                          # all tests (tiny random model, CPU)
python -m relaylm.launch --config configs/local.toml         # coordinator + 3 stages + standby
python -m relaylm.client --prompt "The capital of France is" # in another shell
python -m relaylm.bench --requests 48 --max-new-tokens 64    # load test
python scripts/phase1_gate.py --config configs/local.toml    # golden match + micro-batch speedup
python scripts/phase2_gate.py --config configs/local.toml    # kill -9, short pause, zombie
python scripts/phase3_gate.py --config configs/qwen1.5b.toml # strategies A/B/C, coordinator kill, proxy
python scripts/demo.py --kill stage1 --at 20 --kill coordinator --at 60   # live demo, Qwen2.5-1.5B
python scripts/experiments.py e1 --config configs/qwen1.5b.toml           # e1 to e5, CSVs in results/experiments/
python scripts/plots.py                                      # figures + summary.md in results/plots/
```

Fault injection by hand, against a launcher started with `--restart` (process ids are in the log directory):

```bash
python -m relaylm.launch --config configs/local.toml --restart --log-dir logs/demo
python -m relaylm.faults --log-dir logs/demo kill stage1                # kill -9
python -m relaylm.faults --log-dir logs/demo pause stage2 --seconds 4   # SIGSTOP, then SIGCONT
python -m relaylm.launch --config configs/local.toml --restart --strategy C --wal logs/demo/c.wal
python -m relaylm.faults --log-dir logs/demo kill coordinator          # restarts from the log
```

`configs/local.toml` loads Qwen2.5-0.5B (about 2 GB of fp32 weights across the stages); `configs/qwen1.5b.toml` loads Qwen2.5-1.5B (6.2 GB), the model for the final runs. The launcher prints where each process logs; the cluster is ready once the coordinator has configured the pipeline (epoch 1) and, with strategy C, armed the standby.

On Ada:

```bash
mkdir -p logs/slurm
sbatch --constraint=2080ti slurm/check_gpu.sbatch      # env check + golden outputs, RTX 2080 Ti
sbatch --nodelist=gnode002 slurm/check_gpu.sbatch      # same on an untagged (GTX 1080 Ti) node
sbatch slurm/one_node.sbatch                           # cluster starts and heartbeats (Phase 0 gate)
sbatch --constraint=2080ti slurm/phase1_gate.sbatch    # Phase 1 gate on one 4-GPU node
sbatch --constraint=2080ti slurm/phase2_gate.sbatch    # Phase 2 gate (add --seed N to vary faults)
sbatch --constraint=2080ti slurm/phase3_gate.sbatch    # Phase 3 gate on Qwen2.5-1.5B
sbatch --constraint=2080ti slurm/experiment.sbatch e1  # one experiment (e1 to e5) per job
slurm/twonode.sh e5n --trials 3                        # E5n over two nodes (two jobs, RTX 2080 Ti)
slurm/twonode.sh e6                                    # E6: GTX 1080 Ti node + RTX 2080 Ti node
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
