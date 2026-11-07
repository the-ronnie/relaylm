# RelayLM

A fault-tolerant pipeline-parallel LLM inference service that adapts to mixed GPU types. Distributed Systems major project, Project 55 (Team 60): Rohan Agarwal, Aman Uniyal.

RelayLM splits one decoder-only model across 3–4 GPU workers and keeps serving when a stage crashes, a stage pauses and later resumes, or the coordinator restarts. Output stays exactly-once and in order, and matches single-process greedy decoding.

## Docs

- [Project plan and scope review](docs/PLAN.md): corrections to the scope report, revised scope tiers, timeline, experiments, risks
- [Checklist](CHECKLIST.md): phase-by-phase tasks and gates

## Status

- Phase 0 (setup): done Nov 7, except booking the two-node allocation.
- Phase 1 (pipeline baseline): our own Qwen2 layer loop split across 3 stage processes over gRPC, continuous batching over several micro-batches in flight, streaming client. Awaiting review. Failure handling starts in Phase 2.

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
```

`configs/local.toml` loads Qwen2.5-0.5B (about 2 GB of fp32 weights across the stages). The launcher prints where each process logs; the cluster is ready once the coordinator has configured the pipeline (epoch 1).

On Ada:

```bash
mkdir -p logs/slurm
sbatch --constraint=2080ti slurm/check_gpu.sbatch      # env check + golden outputs, RTX 2080 Ti
sbatch --nodelist=gnode002 slurm/check_gpu.sbatch      # same on an untagged (GTX 1080 Ti) node
sbatch slurm/one_node.sbatch                           # cluster starts and heartbeats (Phase 0 gate)
sbatch --constraint=2080ti slurm/phase1_gate.sbatch    # Phase 1 gate on one 4-GPU node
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
| `relaylm/coordinator/` | Coordinator: membership and leases, pipeline configuration, scheduler |
| `relaylm/stage/` | Stage and standby workers; `runtime.py` is a stage's data path |
| `relaylm/client.py`, `relaylm/bench.py` | Streaming client and load generator |
| `relaylm/launch.py` | Start every process from one config (`Cluster` class) |
| `scripts/phase1_gate.py` | Phase 1 gate |
| `relaylm/reference.py`, `scripts/make_golden.py` | Single-process reference and golden outputs |
| `relaylm/correctness.py`, `scripts/compare_golden.py` | Token-by-token comparison |
| `scripts/check_env.py` | GPU, PyTorch and determinism check |
| `slurm/` | Ada job scripts |
| `golden/` | Golden outputs per model and GPU type |
