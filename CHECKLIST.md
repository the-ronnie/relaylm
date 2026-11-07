# RelayLM Checklist

Tick items as you finish them (`- [x]`). Owners: **R** = Rohan (model side), **A** = Aman (coordinator side). The reasoning behind each item is in [docs/PLAN.md](docs/PLAN.md).

## Phase 0: setup (Nov 8–9)

- [ ] Both: freeze the `.proto` file with every message, each carrying epoch, request ID and step
- [ ] R: conda env on Ada with PyTorch 2.4.1 + CUDA 11.8; confirm it runs on both 1080 Ti and 2080 Ti with deterministic mode and `CUBLAS_WORKSPACE_CONFIG=:4096:8`
- [ ] R: single-process reference with HF Transformers; save golden outputs for 20 fixed prompts
- [ ] A: repo layout, pytest, one-command local launcher, SLURM script for one 4-GPU node
- [ ] A: request the two-node allocation for Nov 22–26

**Gate:** golden outputs saved; empty services start and exchange Heartbeat.

## Phase 1: pipeline baseline (Nov 10–13)

- [ ] R: own layer loop and KV cache; matches HF on one GPU token for token
- [ ] R: stage server owning a layer range; ForwardBatch with tensors as raw bytes plus dtype and shape
- [ ] R: last stage samples greedily and sends TokenResult
- [ ] A: coordinator with Submit/TokenStream, request table and step scheduler
- [ ] A: continuous batching with S micro-batches in flight; Release frees KV slots
- [ ] A: correctness checker (diff against golden, first step where output diverges)

**Gate:** 3-stage pipeline on one node matches golden at batch size 1; throughput rises with micro-batches. The node's fourth GPU is kept for the standby.

## Phase 2: fault-tolerance core (Nov 14–17)

- [ ] A: heartbeats, leases on the coordinator clock with safety margin, failure declaration
- [ ] A: epochs and Reconfigure; every receiver rejects older epochs
- [ ] R: strategy A, a replacement stage rebuilds KV by replaying prompt plus generated tokens
- [ ] A: dedup on (request, step) before the client stream
- [ ] Both: fault scripts (kill -9, SIGSTOP/SIGCONT) with fixed seeds; protocol test per guarantee

**Gate (tier 1 complete):** kill a stage mid-generation, output still matches golden, zombie test passes.

## Phase 3: recovery strategies and durability (Nov 18–21)

- [ ] R: strategy C, incremental KV streaming every k steps to the standby's host RAM; promotion under a new epoch
- [ ] R: strategy B, KV checkpoint to local SSD, restart on same GPU, short replay
- [ ] A: write-ahead log with group commit; coordinator restart; client resume from step
- [ ] A: delay/drop proxy and coordinator step retries
- [ ] R: move to Qwen2.5-1.5B and re-check golden outputs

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

- [ ] A: live demo script, kill a stage while the client stream continues
- [ ] Both: report covering design, guarantees, failure model, results and limitations
- [ ] Both: README with local and SLURM one-command launch

## Open questions

- [ ] Confirm the hard submission date (plan assumes Nov 29)
- [ ] Confirm whether any Project 38 code exists
- [ ] Book two-node allocation for Nov 22–26
- [ ] Decide standby GPU type and node
- [ ] Decide behaviour after the standby is promoted (fall back to A, or new standby)
