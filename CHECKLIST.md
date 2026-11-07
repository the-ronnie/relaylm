# RelayLM Checklist

Tick items as you finish them (`- [x]`). The reasoning behind each item is in [docs/PLAN.md](docs/PLAN.md).

## Phase 0: setup (Nov 8–9)

- [x] Freeze the `.proto` file with every message, each carrying epoch, request ID and step — `proto/relaylm/rpc/relaylm.proto`
- [x] Conda env on Ada with PyTorch 2.4.1 + CUDA 11.8; confirm it runs on both 1080 Ti and 2080 Ti with deterministic mode and `CUBLAS_WORKSPACE_CONFIG=:4096:8` — env check passed on gnode017 (1080 Ti) and gnode056 (2080 Ti), reports in `results/env/`
- [x] Single-process reference with HF Transformers; save golden outputs for 20 fixed prompts — `golden/Qwen--Qwen2.5-0.5B/`, identical on both GPU types (20/20 prompts)
- [x] Repo layout, pytest, one-command local launcher, SLURM script for one 4-GPU node
- [ ] Request the two-node allocation for Nov 22–26

**Gate: passed Nov 7.** Golden outputs saved; coordinator, 3 stages and standby exchange heartbeats locally and on Ada (gnode058, 4× RTX 2080 Ti).

Findings:
- Raw fp32 results differ between GPU types (fingerprints in `results/env/`), but greedy tokens matched on all 20 prompts × up to 64 tokens. Keep reporting match rate for longer and batched runs.
- Ada compute nodes don't mount `/share1` and can't reach the login node; jobs cache model weights on node-local `/scratch` (see README).
- Home on Ada has about 5.7 GB free after the env (4.6 GB).

## Phase 1: pipeline baseline (Nov 10–13)

- [x] Own layer loop and KV cache; matches HF on one GPU token for token — `relaylm/model/`; bit-exact logits vs HF on CPU, 20/20 golden on both GPU types
- [x] Stage server owning a layer range; ForwardBatch with tensors as raw bytes plus dtype and shape — `relaylm/stage/runtime.py`
- [x] Last stage samples greedily and sends TokenResult
- [x] Coordinator with Submit/TokenStream, request table and step scheduler — `relaylm/coordinator/scheduler.py`
- [x] Continuous batching with S micro-batches in flight; Release frees KV slots
- [x] Correctness checker (diff against golden, first step where output diverges) — done early in Phase 0: `relaylm/correctness.py`, `scripts/compare_golden.py`

**Gate: passed Nov 7** on gnode058 (4× RTX 2080 Ti) and gnode042 (4× GTX 1080 Ti). 3-stage pipeline matches golden 20/20 one at a time and also 20/20 with all 20 prompts batched; 3 micro-batches give 2.74× (2080 Ti) and 2.62× (1080 Ti) the throughput of 1. Results in `results/phase1/`.

Findings:
- Batching didn't change any token for these 20 prompts × 64 tokens, because attention runs per request with the same shapes as batch size 1; only the linear layers see the whole batch.
- Throughput is low in absolute terms (about 140 tok/s, about 270 ms per token per request at 48 concurrent requests) and identical on both GPU types: stages are CPU-bound at about 3 ms per request per batch, launching attention kernels one request at a time. Batching attention across requests would speed this up but may change rounding.

## Phase 2: fault-tolerance core (Nov 14–17)

- [ ] Heartbeats, leases on the coordinator clock with safety margin, failure declaration
- [ ] Epochs and Reconfigure; every receiver rejects older epochs
- [ ] Strategy A, a replacement stage rebuilds KV by replaying prompt plus generated tokens
- [x] Dedup on (request, step) before the client stream — done early in Phase 1 (`Scheduler.on_tokens`)
- [ ] Fault scripts (kill -9, SIGSTOP/SIGCONT) with fixed seeds; protocol test per guarantee

**Gate (tier 1 complete):** kill a stage mid-generation, output still matches golden, zombie test passes.

## Phase 3: recovery strategies and durability (Nov 18–21)

- [ ] Strategy C, incremental KV streaming every k steps to the standby's host RAM; promotion under a new epoch
- [ ] Strategy B, KV checkpoint to local SSD, restart on same GPU, short replay
- [ ] Write-ahead log with group commit; coordinator restart; client resume from step
- [ ] Delay/drop proxy and coordinator step retries
- [ ] Move to Qwen2.5-1.5B and re-check golden outputs

**Gate: feature freeze Nov 21.** All three strategies run on one node (3 stages plus standby) under the fault scripts.

## Phase 4: experiments (Nov 22–26)

- [ ] E1 recovery preserves output (A/B/C, batch 1 vs 32)
- [ ] E2 checkpoint crossover (context 256–4,096, interval k)
- [ ] E3 fencing (pause below/above lease, delay/drop)
- [ ] E4 throughput and latency vs single process, static batching, one-at-a-time
- [ ] E5 network cost (one vs two nodes, fp32 vs fp16)
- [ ] E6 cost-model placement vs equal split (tier 3 only)
- [ ] Scripts write CSV; plots generated from CSV only

## Phase 5: report and demo (Nov 27–29)

- [ ] Live demo script, kill a stage while the client stream continues
- [ ] Report covering design, guarantees, failure model, results and limitations
- [ ] README with local and SLURM one-command launch

## Open questions

- [ ] Confirm the hard submission date (plan assumes Nov 29)
- [ ] Confirm whether any Project 38 code exists
- [ ] Book two-node allocation for Nov 22–26
- [ ] Decide standby GPU type and node
- [ ] Decide behaviour after the standby is promoted (fall back to A, or new standby)
