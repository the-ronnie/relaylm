# RelayLM Checklist

Tick items as you finish them (`- [x]`). The reasoning behind each item is in [docs/PLAN.md](docs/PLAN.md).

## Phase 0: setup (Nov 8–9)

- [x] Freeze the `.proto` file with every message, each carrying epoch, request ID and step — `proto/relaylm/rpc/relaylm.proto`
- [x] Conda env on Ada with PyTorch 2.4.1 + CUDA 11.8; confirm it runs on both 1080 Ti and 2080 Ti with deterministic mode and `CUBLAS_WORKSPACE_CONFIG=:4096:8` — env check passed on gnode017 (1080 Ti) and gnode056 (2080 Ti), reports in `results/env/`
- [x] Single-process reference with HF Transformers; save golden outputs for 20 fixed prompts — `golden/Qwen--Qwen2.5-0.5B/`, identical on both GPU types (20/20 prompts)
- [x] Repo layout, pytest, one-command local launcher, SLURM script for one 4-GPU node
- [x] Two nodes without the booked allocation — Ada allows one node per job but four GPUs per user, so a two-node run is two jobs that meet through home: `slurm/twonode.sh` submits the tail (an agent, `relaylm/twonode.py`) and then the head on another node (Nov 19)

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

- [x] Heartbeats, leases on the coordinator clock with safety margin, failure declaration — `relaylm/coordinator/membership.py`, control loop in `relaylm/coordinator/server.py`
- [x] Epochs and Reconfigure; every receiver rejects older epochs — stages (`relaylm/stage/runtime.py`) and coordinator (`Scheduler.on_tokens`); a fenced worker exits with code 3
- [x] Strategy A, a replacement stage rebuilds KV by replaying prompt plus generated tokens — `Scheduler.resume`; token-by-token replay by default (exact), single-prefill replay as an option
- [x] Dedup on (request, step) before the client stream — done early in Phase 1 (`Scheduler.on_tokens`)
- [x] Fault scripts (kill -9, SIGSTOP/SIGCONT) with fixed seeds; protocol test per guarantee — `relaylm/faults.py`, `scripts/phase2_gate.py`; `tests/test_recovery.py`, `tests/test_stage_runtime.py`, `tests/test_faults.py`

**Gate (tier 1 complete): passed Nov 8** on gnode059 (4× RTX 2080 Ti) and gnode042 (4× GTX 1080 Ti). Six seeded kill -9 trials at batch size 1 all matched golden exactly; a kill with all 20 prompts in flight gave 20/20 exact with no replay mismatches; a pause shorter than the lease caused no recovery; the zombie was fenced (exit 3) and every stream stayed in order without repeats. Results in `results/phase2/`.

Findings:
- A stall after a kill is detection + reconfiguration + replay. Detection takes lease + margin (about 2.5 s), unless the coordinator's own send to the first stage fails, which is noticed at once. Reconfiguration takes about 0.01 s if the spare already holds the layers, 0.3–1.5 s if it has to load them. Exact replay costs about 0.1 s per generated token for a single request (the same as normal decoding); with 20 requests in flight, 70 tokens replayed in about 1 s.
- Measured stalls: 1.5–1.7 s for a killed first stage, 3.6 s for a stage killed early in a request, up to 6.5 s when 49 tokens had to be replayed. The prefill replay mode would cut replay to one pass but may change rounding (kept off: exact matching decided Nov 8).
- The first gate run (`results/phase2/gnode062_rtx-2080-ti_run1.json`) passed but showed slow paths: the coordinator retried a dead first stage until its lease ran out (4.2 s stall), stopped checking leases during a reconfiguration, and gRPC channels carried reconnect backoff over from a dead peer. Fixed: unreachable stages are replaced at once, leases are checked while waiting, connections are fresh per epoch.
- Review after the gate found two liveness bugs, now fixed: a failure declared in the instant between "recovery done" and resuming the scheduler let it run on the epoch being replaced (groups then waited for the 30 s step timeout), and Release went to stages one at a time, so a paused stage delayed freeing KV everywhere for 10 s. Neither could let a wrong token through.
- In the gate the zombie never got a stale result through to anyone (0 refused), most likely because its heartbeat is rejected right after it resumes and it exits before its send thread delivers anything. The in-process zombie test checks that stale sends are refused.

## Phase 3: recovery strategies and durability (Nov 18–21)

- [x] Strategy C, incremental KV streaming every k steps to the standby's host RAM; promotion under a new epoch — `relaylm/stage/checkpoints.py` (RamStore), checkpoint thread in `relaylm/stage/runtime.py`, restore points in `Coordinator._restore_points`; the standby preloads every layer; after a promotion the restarted stage becomes the new standby
- [x] Strategy B, KV checkpoint to local SSD, restart on same GPU, short replay — DiskStore in `relaylm/stage/checkpoints.py`; the coordinator waits for the restarted stage (`recovery.restart_wait_s`)
- [x] Write-ahead log with group commit; coordinator restart; client resume from step — `relaylm/coordinator/wal.py`, `Coordinator._load`, `generate(resume=True)`; `tests/test_wal.py`, `tests/test_restart.py`
- [x] Delay/drop proxy and coordinator step retries — `relaylm/proxy.py`, `timing.retry_after_s`, stages recompute a repeated micro-batch (`StageRuntime._prepare_repeat`); `tests/test_proxy.py`
- [x] Move to Qwen2.5-1.5B and re-check golden outputs — `configs/qwen1.5b.toml` (layers 10/9/9); golden outputs identical on GTX 1080 Ti and RTX 2080 Ti (20/20, `golden/Qwen--Qwen2.5-1.5B/`); Phase 1 gate on 1.5B passed on RTX 2080 Ti (own loop 20/20, pipeline 20/20 one at a time and batched, 2.42× with 3 micro-batches) and GTX 1080 Ti (all 20/20, 2.50×)

**Gate: feature freeze Nov 21. Passed Nov 8** on gnode058 (4× RTX 2080 Ti) and gnode042 (4× GTX 1080 Ti) with Qwen2.5-1.5B (`results/phase3/`). For each of A, B and C: four seeded kill -9 trials at batch size 1 all matched golden exactly, and a kill with all 20 prompts in flight gave 20/20 exact. kill -9 of the coordinator with all prompts in flight: it restarted from its log, all 20 streams resumed, 20/20 exact, nothing replayed. Behind the delay/drop proxy (2% of Forward/ReportTokens dropped, 2 ± 1 ms delay): 15 of 1,093 calls dropped (15 of 1,098 on the 1080 Ti), every one repaired by a resend, 20/20 exact, no reconfiguration. On the 1080 Ti, client stalls were 1.8–9.9 s for A, 4.8–6.4 s for B and 2.6–3.7 s for C; the coordinator restart left a longest client gap of 6.5 s.

Findings:
- Detection takes 2.5–2.7 s for every strategy (lease 2 s + margin 0.5 s + up to one heartbeat interval), except a killed first stage, which the coordinator's own send notices at once.
- What follows depends on the strategy. A replays every generated token at the normal decode speed (56 tokens took 6.8 s; stalls 2.0–9.2 s). B waits for the launcher to restart the stage and load its weights (2.2–6.2 s; the first stage is slowest because it also loads the embedding), then replays at most 3 tokens (stalls 5.3–6.7 s). C promotes the standby at once and replays at most 3 tokens (stall 3.1 s when the standby already had every layer).
- So B beats A only once the replay would take longer than a process restart (here, beyond roughly 30–40 generated tokens), while C beats both whenever it has a standby. E2 measures the crossover properly.
- Review after the gate: C's second and third promotions took 1.9–3.0 s longer, because the new standby (a restarted stage) only held its own layers and loaded the rest on promotion. Fixed: a worker armed as standby now loads every layer in the background right after it accepts the role.
- Bugs found in Phase 3 testing, all fixed before the gate: C preferred a quickly restarted, empty stage over the standby's checkpoint; restore points assumed survivors hold every generated token's KV, which is false while a replay is still running (now tracked per request); a just-replaced stage could be picked as the next standby while its lease was running; listing disk checkpoints raced with deleting them; the proxy passed "no deadline" on as a 9e18 s timeout; a gate run once stayed alive after finishing until its time limit (scripts now exit at once).

## Phase 4: experiments (Nov 22–26)

- [x] E1 recovery preserves output (A/B/C, batch 1 vs 32) — 36 kill -9 trials, all 594 responses exact, no replay mismatches; mean stall 6.7 s (A), 6.2 s (B), 2.3 s (C) one request at a time, 8.4 / 6.6 / 3.4 s with 32
- [x] E2 checkpoint crossover (context 256–4,096, interval k) — 130 trials with a recovery, all 520 responses same as without failure (135 kills were scheduled, but in the first run's five 4096-token cells killed at step 112 the kill never fired, see below; each cell pools one trial from that first run, recorded before the kill-trigger fix, with two from the re-run); recovery after detection: A grows with tokens to replay (2–13 s), B roughly flat at its restart (3.9–6.5 s; beats A after ~50 tokens with 256-token prompts and from the first kill with 1024-token prompts, but with 4096-token prompts killed at step 16 the two are even, 4.8 vs 4.7 s), C 0.14 s (k=1), 0.6 s (k=4), 1.7 s (k=16); steady cost (the three runs of one setup spread by up to 27% of their median, so smaller differences are noise): k=1 costs 12–14%, and C at 4096-token prompts 25–33% (prompt KV over gRPC); B's disk writes no visible cost
- [x] E3 fencing (pause below/above lease, delay/drop) — no wrong, repeated or out-of-order token anywhere; pauses under 2.5 s cost their length, longer ones are cut off at 3.0–3.5 s; up to 10% of pipeline messages dropped, 20/20 exact every time; 70% of heartbeats lost: 45 false failures, 3 of 4 requests failed explicitly after 10 recoveries; pauses ran three times each, the drop/delay and heartbeat-loss sweeps once per level
- [x] E4 throughput and latency vs single process, static batching, one-at-a-time — 3 stages with 4 micro-batches 116 tok/s vs 51 for a 1-stage pipeline on one GPU (2.3×; the "single process" baseline is RelayLM with one stage, still behind the coordinator and gRPC), static batching 91, one at a time 8 (one run); median first token under 0.33 s at up to 8 req/s with continuous batching (p99 up to 0.61 s), 2.2–6.3 s with static (open-loop sweep: one run per rate)
- [x] E5 network cost (fp32 vs fp16) — one node: 16 KB/token between stages in fp32, 8.1 in fp16 (still 96/96 exact on one node; across two nodes, E5n, fp16 was not: see below); C's checkpoints 62–75 KB/token, 4.6× the activations; throughput differences within ±5% run-to-run spread
- [x] E5n network cost across two nodes (Nov 19, gnode088 + gnode059, RTX 2080 Ti, two jobs) — the same 2-stage pipeline with stage 1 or the standby on this node or the other: moving the standby (5–6 MB/s of checkpoints over the network) changed throughput by +1%, moving stage 1 cost 9.5%, all from that node running the stage 15% slower (156 vs 136 ms per micro-batch; round trip 0.20 ms vs 0.15 ms within a node, link ~100 MB/s); every fp32 run exact, but with fp16 activations 31 of 32 requests were exact in each of the six runs (186/192, 98.8% of tokens matching, wherever stage 1 ran): fp16 rounding can change a greedy choice, so exactness is claimed for fp32 only; kill -9 with the replacement on the other node: C 24/24 exact, stall 3.3 s median; A 24/24 exact, stall 9.8 s (lease, 5 s restart, replay)
- [x] E6 cost-model placement vs equal split (tier 3) — Nov 19, four stages on two nodes: gnode047 + gnode088 (both RTX 2080 Ti, as it turned out) and gnode017 (GTX 1080 Ti) + gnode088 (RTX 2080 Ti). Equal, spec-sheet (by memory bandwidth), profiled (per-node stage-time profile, `scripts/profile_layers.py` + `relaylm/placement.py`) and calibrated (the profile rescaled by one live run of the equal split) splits. Every output exact on mixed GPUs (432/432; 864/864 on both pairs). No split beat the run-to-run spread (132–147 tokens/s; the +6.1% and +7.9% medians for the spec-sheet and profiled splits on mixed GPUs fall inside the equal split's own 134–147 range, so they are noise): stages are CPU-bound, so the 1080 Ti node ran a layer as fast as a 2080 Ti node (8.2 vs 8.1 ms), and node load moved stage times by 10–25% between runs. The standalone profile overrated gnode088's stage time by ~30% (twice); the profiled split was 4% slower on the first pair; calibrated, the model kept the equal split
- [x] Scripts write CSV; plots generated from CSV only — `scripts/experiments.py` (e1–e6, e5n) writes `results/experiments/<exp>/*.csv`, `scripts/plots.py` makes the figures and `summary.md` from them (`results/plots/`)

First runs (Nov 8, RTX 2080 Ti) and what they found, all fixed in 35920b2:
- gRPC's default 4 MB receive limit. A micro-batch of 1024-token prompts is 25 MB of activations (E2), and a stage's merged KV checkpoints for 32 requests also passed 4 MB (E1 and E5, strategy C). The receiver refused them with RESOURCE_EXHAUSTED; the stage retried, the coordinator's step timeout recovered the pipeline every 30 s, and each request gave up after ten recoveries. Outputs never went wrong, and C fell back to older checkpoints, but E1's C rows at batch 32 replayed 300–600 tokens instead of a few per request. Every server and channel now has no size limit, and checkpoint calls carry at most 32 MB.
- A worker armed as the new standby preloads in the background (6–7 s on a 1080 Ti); a kill right after found it mid-load (promotions of 0.4–2.7 s instead of 0.02 s). Experiments and the gate now wait until the standby reports it holds every layer.
- E3's lost-heartbeat sweep stopped at 50% loss: a worker fenced while the cluster was starting counted as a crash. A fenced exit under the supervisor no longer counts, false failures are counted from fenced restarts (a falsely suspected standby triggers no recovery, so counting recoveries missed it), and a loss level at which the cluster never gets fully up is recorded instead of ending the run.
- Re-run: E1 strategy C, E2, E3 lost heartbeats, E5. E1 A and B, E3 pauses and delay/drop, and E4 were unaffected (no message over 4 MB, no standby) and stand.
- Reviewing the re-runs: recovery records merged a later lease expiry into a recovery that a refused send had already started, reporting 2.5 s of detection for a failure noticed at once (fixed in e4e587a; analyses use the stall minus wait, reconfigure and replay). E2 fired its kill only when the first request reached the step, so in every 4096-token cell the kill at step 112 never happened (that request ended first), and the victim stayed marked dead, which would have stalled the next trial. E2 had one trial per cell, too few for a steady-state overhead of a few percent: re-run with `--reps` for three trials per cell.
- E5 had one run per configuration; two more runs made the medians (throughput spread between runs was up to 17 tokens/s).

Two-node runs (Nov 19) and what they found:
- Ada handed out two faulty idle nodes: gnode069 killed the head job at launch (signal 53), and gnode066 had a GPU nvidia-smi could not read and stalled on the model download. Both job scripts now stop at once on a GPU error, and `slurm/twonode.sh` takes `HEAD_OPTS`/`TAIL_OPTS` to pick nodes that already cache the model.
- Not every untagged node holds GTX 1080 Ti GPUs: gnode047 has RTX 2080 Ti. The first E6 run therefore compares placement on equal GPUs over unequal nodes; the mixed-GPU run used gnode017, a 1080 Ti node checked in Phase 0.
- E5n's second round stopped: its same-node network check read the first round's announcement file and dialled a closed port. Agents now withdraw their announcement when they exit, and each check uses its own directory. All three rounds were rerun on one pair of nodes.
- The dry run of the cross-node kill trials (tiny model, two launchers on one machine) killed stage1 by name; after the first promotion stage1 is the idle standby, so the second "kill" stalled nothing. Trials now kill whichever worker serves the last stage, so the replacement alternates between the nodes.
- On a CPU-only machine each stage splits the cores among the stages on its own host; a stage placed on another host (127.0.0.2 in the dry run) counts itself alone, and two stages oversubscribed the cores 25×. GPU stages use one thread, so the Ada runs are unaffected; dry runs set `RELAYLM_TORCH_THREADS`.
- E6: a one-off profile on a shared node can be wrong; calibrating it on a live run of the equal split before choosing a split was added after the first run.
- Audit (Dec 1): a request's last tokens and its finish are separate log records, so a coordinator killed between the two restarted that request as running, and it generated past EOS or one token past `max_new_tokens`. Never seen in a run (every coordinator-kill run stayed exact); `restore_requests` now finishes such a request, with a test in `tests/test_scheduler.py`.
- Audit (Dec 1), robustness, none seen in a run, each with a test:
  - Every client stream held one of the coordinator's 64 server threads, which heartbeats share, so about 60 open streams could starve heartbeats and get healthy workers fenced. Streams are now capped (`max_client_streams`, refused past it) with 16 threads kept for workers.
  - A forward pass that failed partway (an out-of-memory error, say) left some layers' KV one step longer than others, and the resend then ran attention over duplicated keys. Every layer is now cut back to where the batch started.
  - An exception could end the coordinator's control thread (detection and recovery stopped for good) or a stage's compute thread (a stage that still heartbeats but never computes), and a Reconfigure waited for that thread with no timeout. Both threads now log and carry on, and Reconfigure gives up after `reconfigure_timeout_s`.
  - A disk error in the write-ahead log's writer stopped it silently, so no token became visible again. The coordinator now exits with code 4 and the launcher restarts it from the log.
  - A delayed heartbeat from an older incarnation could replace the newer member; it is now refused. The tiny test model gave nearly the same tokens for every prompt, so its weights are now larger (0.2 initialisation) and every prompt gives a different sequence.
- Review after the runs: a session whose tail failed to start left the head's coordinator and stages running (`__exit__` does not run when `__enter__` raises), holding their ports for the next session. It never happened in a run; fixed in 64a1f96 with a test.

## Phase 5: report and demo (Nov 27–29)

- [x] Live demo script, kill a stage while the client stream continues — `scripts/demo.py` (kills a stage and the coordinator mid-stream, then checks the output against a fault-free run); on Ada (`slurm/demo.sbatch`, gnode059): stage kill 3.2 s, coordinator kill 6.2 s, output identical to a fault-free run
- [x] Report covering design, guarantees, failure model, results and limitations — `docs/RelayLM_report.pdf` (exported Dec 1 from https://claude.ai/artifact/CRkz8JZqSrAAfw47eZ7s3U; charts drawn from the experiment CSVs)
- [x] README with local and SLURM one-command launch

## Open questions

- [x] Confirm the hard submission date (plan assumes Nov 29) — Dec 1; every phase was done by Nov 19
- [x] Confirm whether any Project 38 code exists — none; everything was written for this project
- [x] Book two-node allocation for Nov 22–26 — not needed: two jobs within the per-user limits gave two nodes (Nov 19)
- [x] Decide standby GPU type and node — same node and GPU type as the stages (fourth GPU of the node), so a promotion changes neither speed nor rounding
- [x] Decide behaviour after the standby is promoted (fall back to A, or new standby) — new standby: the next live worker that serves nothing (the crashed stage, restarted by the launcher) is armed with a reconfiguration that keeps all KV; until then the next failure falls back to A, and with no spare at all the coordinator waits
