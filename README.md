# RelayLM

A fault-tolerant pipeline-parallel LLM inference service that adapts to mixed GPU types. Distributed Systems major project, Project 55 (Team 60): Rohan Agarwal, Aman Uniyal.

RelayLM splits one decoder-only model across 3–4 GPU workers and keeps serving when a stage crashes, a stage pauses and later resumes, or the coordinator restarts. Output stays exactly-once and in order, and matches single-process greedy decoding.

## Docs

- [Project plan and scope review](docs/PLAN.md): corrections to the scope report, revised scope tiers, timeline, experiments, risks
- [Checklist](CHECKLIST.md): phase-by-phase tasks with owners

## Status

Phase 0 (setup) starts Nov 8, 2026. No code yet.
