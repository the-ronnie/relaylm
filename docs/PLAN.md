# RelayLM: Scope Review and Project Plan

Nov 7, 2026 · Rohan Agarwal, Aman Uniyal (Team 60, Project 55)

The RelayLM design is sound, but four claims in the scope report need correcting before you build. The timeline also has to be re-planned, because the Nov 8 must-have milestone is the day after work starts.

Task tracking lives in [CHECKLIST.md](../CHECKLIST.md).

## Verdict

Keep the project. The architecture, failure model and three-way recovery comparison make a strong distributed-systems project. The bandwidth numbers in the report check out: 57 KB of KV cache per token and about 200 KB per decode hop for Qwen2.5-1.5B in fp32.

**What holds up**

- Epoch fencing plus (request, step) deduplication is the right core for exactly-once, in-order output.
- Comparing full replay, checkpoint plus replay, and hot standby, and finding the context length where checkpointing starts to pay off, is a clear, measurable research question.
- The non-goals are sensible, and building leases, the log and checkpointing yourselves keeps your contribution visible.

**What has to change**

1. **Exact-match correctness is promised too broadly.** Batch composition and GPU model both change fp32 results, so "every completed response matches single-process inference" will fail even with no faults.
2. **The pipeline as described runs one stage at a time.** With the coordinator issuing one decode step at a time, three of four GPUs sit idle. The efficiency goal needs several micro-batches in flight.
3. **Several recovery paths are underspecified:** coordinator restart while leases are active, client stream resume, what happens after the standby is used, and where strategy B's checkpoints are stored.
4. **The schedule doesn't work from today.** Must-haves were due Nov 8 and the freeze was Nov 15. Starting Nov 7, that leaves one week to build everything. The plan below re-orders the work and marks what to cut.

## Corrections

Each row is a statement in the scope report, why it is wrong or incomplete, and the replacement wording or design. The first four change what you promise; the rest change what you build.

| # | Report says | Problem | Correction |
| --- | --- | --- | --- |
| 1 | Every completed request matches single-process greedy output | Continuous batching changes which kernels and padding a request sees, and 1080 Ti vs 2080 Ti give different fp32 rounding. When the top two token scores are nearly tied, that rounding can flip the chosen token | Two-tier claim. (a) Exact match with batch size 1 on one GPU type, with and without failures. (b) Under batching or mixed GPUs, report token-match rate and the step where output first diverges from the reference |
| 2 | fp32 with TF32 disabled | Neither Pascal (1080 Ti) nor Turing (2080 Ti) has TF32, so the setting does nothing | Drop the TF32 line. Keep fp32, `torch.use_deterministic_algorithms(True)` and fixed seeds. Also set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, or deterministic mode raises errors on cuBLAS calls |
| 3 | Compare fp32 with fp16 transfers | fp16 activations or KV checkpoints change downstream results, so exact match no longer holds | fp16 is a separate, labelled mode in the communication experiment only. Correctness runs and checkpoints stay fp32 |
| 4 | At most one worker serves a layer range per epoch, enforced by leases | Leases measured only on the coordinator's clock detect failures but don't prevent stale messages. Epoch checks at receivers are what stop a stale worker | State it as: epochs keep the system safe, leases detect failures. Every receiver drops messages whose epoch is below its current one |
| 5 | Coordinator schedules the next decode step after a token returns | One batch in flight means only one stage is busy, so throughput is no better than one GPU, and worse once network hops are added | Keep at least S micro-batches in flight (S = number of stages), each a group of requests. This window is your credit limit |
| 6 | Restarted coordinator replays the log and resumes | Missing ordering rules. A stage could still hold a lease granted before the crash | Write the new epoch to the log and fsync before sending Reconfigure. After restart, wait one full lease period before declaring failures or granting the next epoch |
| 7 | Client receives each token exactly once | Holds inside the coordinator, but a client whose stream drops on coordinator restart has no way to resume | Submit carries a client request ID, so a resubmitted request isn't processed twice. TokenStream takes `resume_from_step`, and the coordinator re-sends from the log |
| 8 | Log of accepted requests, emitted steps and epochs | fsync per token per request is very slow | Group commit: one fsync per decode iteration for all token records. Request acceptance and epoch changes fsync before they are acknowledged |
| 9 | Standby replaces any stage | After one promotion there is no standby, and a second failure is unhandled | After promotion, fall back to strategy A for the next failure, or restart the crashed process as the new standby. Say which in the report |
| 10 | Strategy B: KV checkpoint plus short replay | Checkpoint destination isn't defined. Node-local SSD only helps a process restarted on the same node | B = crashed stage restarts on the same GPU, reloads weights and the last KV checkpoint from local SSD, then replays tokens since it. C = standby already has weights and KV. The difference (weight load time) is what the comparison measures |
| 11 | Stream KV to standby every k tokens | For a batch of 32, all layers produce about 1.8 MB of new KV per step. Across Gigabit that is about 16 ms per step, which competes with activation traffic | Put the standby on the same node as most stages. Send only the new KV, batched every k steps. Hold standby KV copies in pinned host RAM, not GPU memory |
| 12 | Messages may be dropped | gRPC over TCP doesn't drop. Drops come only from your proxy, and nothing says who retries | The coordinator re-issues a step after a timeout. Receivers ignore a ForwardBatch or TokenResult they have already seen, keyed on (epoch, request, step) |
| 13 | Five 11 GB GPUs across two nodes | How the GPUs are split between nodes, and the standby's GPU type, aren't given. If standby and failed stage differ in GPU type, post-recovery speed and outputs change | Fix the layout. For example: node A (2080 Ti) runs stages 1–2 and the standby; node B (1080 Ti) runs stages 3–4. The promoted standby keeps the failed stage's layer range; no re-balancing. Run exact-match recovery tests on one node, where all GPUs are the same type. When the 2080 Ti standby replaces a 1080 Ti stage, report match rate instead |
| 14 | Qwen2.5-1.5B split across 3–4 GPUs | It fits on one 11 GB GPU, so a reviewer will ask why pipeline it | One sentence: the size is chosen so a single-GPU reference exists for correctness checking. The fault-tolerance results don't depend on model size |

Two implementation notes:

- Qwen2.5-0.5B and 1.5B tie the output head to the input embedding, so both the first and last stage need that matrix.
- Continuous batching with your own KV cache needs per-request lengths and an attention mask. Run prefill and decode as separate iterations, and leave chunked prefill out of scope.

## Revised scope

Build in this order and stop at whatever tier the calendar allows. Tier 1 alone is a complete, defensible project: a fault-tolerant pipeline with a correctness guarantee and one recovery strategy.

**Tier 1: must have (feature freeze gate)**

- Own layer loop and KV cache for Qwen2.5-0.5B, split across 3–4 stage processes over gRPC
- Single-process reference and a correctness checker (token-by-token diff, first step where output diverges)
- Coordinator with continuous batching and at least S micro-batches in flight
- Heartbeats, leases, epochs and fencing; Reconfigure message
- Strategy A (full replay) recovery from a stage crash
- Zombie test: SIGSTOP past lease, SIGCONT, zero stale tokens accepted
- Fault-injection scripts: kill -9, SIGSTOP/SIGCONT

**Tier 2: should have (the research result)**

- Strategy C: hot standby with incremental KV streaming and promotion
- Strategy B: KV checkpoint to local SSD plus short replay
- Write-ahead log with group commit; coordinator restart and client stream resume
- Delay/drop proxy and request retries
- Switch to Qwen2.5-1.5B for final runs

**Tier 3: could have (cut first)**

- Heterogeneity-aware placement with per-layer profiling (needs the two-node allocation)
- fp16 transfer mode
- Credit-based backpressure beyond the fixed in-flight window
- TinyLlama as a second model

Placement moves to tier 3 for three reasons: it doesn't depend on the fault-tolerance work, it needs the scarce two-node allocation, and it is the easiest piece to describe as future work if it slips.

## Timeline

Dates assume final submission around Nov 29, 2026.

| Phase | Dates | Gate |
| --- | --- | --- |
| 0 · Setup | Nov 8–9 | Golden outputs saved; empty services start and exchange Heartbeat |
| 1 · Pipeline baseline | Nov 10–13 | 3-stage pipeline on one node matches golden at batch size 1 (fourth GPU kept for the standby) |
| 2 · Fault-tolerance core | Nov 14–17 | Tier 1 complete |
| 3 · Recovery strategies and durability | Nov 18–21 | **Feature freeze Nov 21**: all three strategies run on one node (3 stages plus standby) |
| 4 · Experiments | Nov 22–26 | Experiment matrix run on two nodes |
| 5 · Report and demo | Nov 27–29 | Submission |

Tier 1 must be complete by the end of Phase 2 (Nov 17). If the hard deadline is Nov 22, Nov 17 becomes the freeze, and Phases 3–4 squeeze into Nov 18–21.

## Work plan

Split the work by area so you rarely touch the same files. Rohan owns the model side (model, stages, KV cache, checkpoints). Aman owns the coordinator side (coordinator, membership, log, fault injection). Each phase ends with a gate you can demo. The task checklist is in [CHECKLIST.md](../CHECKLIST.md).

## Experiments

Six experiments; the first three carry the project. Run each configuration at least 3 times with fixed seeds and report the median and spread.

| # | Question | Vary | Measure | Baseline | Tier |
| --- | --- | --- | --- | --- | --- |
| E1 | Does recovery preserve output? | Strategy A/B/C, failure step, batch size 1 vs 32 | Token-match rate, first step where output diverges | Failure-free run and HF reference | 1 |
| E2 | Where does checkpointing pay off? | Context length 256–4,096 tokens, checkpoint interval k | Recovery time (s), recomputed tokens, steady-state slowdown (%) | Strategy A | 2 |
| E3 | Does fencing hold? | Pause length below and above the lease, message delay/drop rate | Stale or duplicate tokens accepted (target 0), time to detect failure (s) | none (pass/fail) | 1 |
| E4 | Does the pipeline scale? | Micro-batches in flight, stage count, request rate | Throughput (tokens/s), time to first token, p50/p99 latency (ms) | Single process; static batching; one request at a time | 1 |
| E5 | What does the network cost? | One node vs two nodes, fp32 vs fp16 | Bytes per token, step time (ms), checkpoint bandwidth (MB/s) | One-node fp32 | 2/3 |
| E6 | Does cost-model placement help on mixed GPUs? | Equal split vs cost-model split | Slowest-stage time (ms), throughput | Equal-layer split | 3 |

Add static batching as an E4 baseline: beating one-request-at-a-time is expected, so on its own it isn't a strong comparison. Report E1 at batch size 32 as a match rate, not pass/fail (see correction 1).

## Risks and fallbacks

The schedule is the biggest risk. Each technical risk below has a cheaper fallback that still leaves you with a complete project.

| Risk | Likelihood | Fallback |
| --- | --- | --- |
| Phase 1 runs late (own layer loop or batching bugs) | High | Use batch size 1 for the fault-tolerance work, add batching after Phase 2 |
| Two-node allocation not granted in time | Medium | Run everything on one node; drop E6, report E5 as one-node only |
| Batched outputs diverge from reference | High | Expected; report match rate per correction 1. Exact match stays at batch size 1 |
| KV streaming slows every decode step | Medium | Raise k, keep standby on the same node, or report the overhead as a result |
| Standby out of memory with all KV copies | Low | Keep copies in pinned host RAM; load only the failed stage's KV on promotion |
| Write-ahead log fsync too slow | Medium | Group commit per iteration; measure and report the cost |
| PyTorch 2.4.1 / CUDA 11.8 issue on Pascal | Low | Check in Phase 0 on both GPU types before writing model code |
| Own layer loop doesn't match HF bit for bit (different attention code or op order) | Medium | Run the HF reference with eager attention in fp32. If it still differs, use your own loop in one process as the golden output and report agreement with HF separately |

## Open questions

- [ ] What is the hard submission date? This plan assumes Nov 29. If it is Nov 22, freeze at tier 1 on Nov 17 and run experiments Nov 18–21.
- [ ] Is any code already written (Project 38 baseline)? If so, Phase 1 shrinks.
- [ ] Can the two-node allocation be booked for Nov 22–26 instead of Nov 16–22?
- [ ] Which GPU type is the standby, and which node does it sit on?
- [ ] After one promotion, does the system fall back to strategy A or bring up a new standby?
