# Determinism investigation and docs cleanup — branch plan and Spark test protocol

Branch: `perf/ds41-determinism-docs` (independent from base commit `cf3cbaa`, patches
`0001`–`0090`; `develop-1214` is not used or modified by this branch).
Code: `tools/determinism_probe.py`; docs cleanup in `docs/perf-followup-plan.md`,
`docs/prefill-knob-sweep-plan.md`, `docs/perf-investigations.md`, `docs/measurements.md`,
`CHANGELOG.md`, `zig/patches/README.md`. No engine patch in this branch yet.

## Goal

1. Understand the intermittent greedy hash nondeterminism on short prompts (`p4` 200-word prompt,
   occasionally the long `p5` prompt; `tools/determinism_probe.py` uses the fixed-hash gate's 800-word case): isolate whether it is FP8 kernel reduction/batch order,
   prompt-cache state, concurrency, or the draft path; implement a deterministic fix if practical,
   otherwise document the exact repro and known non-determinism with evidence.
2. Clean stale experiment-branch/branch-local patch references in the docs so they point to the
   merged `zig/patches/0090-dsv41-profile-engram-aio.patch`, base commit `cf3cbaa`, and evidence
   under `runs/perf-followup-2026-12-19/` / `runs/perf-investigations-2026-12-19/` on the Spark head.

## What this branch provides

- `tools/determinism_probe.py`: sends the fixed greedy cases `p1`..`p6` (including `p4`/`p5`)
  repeatedly, optionally concurrently (`--parallel N`) or with a unique prefix per request
  (`--fresh-prefix` to isolate prompt-cache hits), and records `token_sha`, `text_sha`, token counts,
  cached tokens, and draft counters. Reports per-case stability and writes JSON; exit 0 only when
  every case is stable. It does not print secrets (key from `API_KEY` or `API_KEY_FILE`).
- Docs cleanup: the two experiment-plan docs and the integration/investigation docs now describe the
  closed branches as historical and point to merged `0090-dsv41-profile-engram-aio.patch` and the
  Spark evidence folders; `zig/patches/README.md`'s `0090` row records the consolidation.

## Known evidence / working hypotheses (from prior runs)

- On `666200ce7376` and `79b...`, fixed greedy hashes match 6/6 in most runs; `p4` (200-word prompt)
  is occasionally nondeterministic and `p5` sometimes. It is not unique to the new image.
- The FP8 routed-MoE prefill path (`TF_DS_MOE_PREFILL_FP8=1`, default on) accumulates each token's
  expert contributions into the fp32 output with `atomicAdd` in `dn_kernel_fp8`; the order of atomic
  additions across experts/CTAs is not fixed, so floating-point rounding can differ run to run when
  routing/draft paths change. The bf16 prompt path (`TF_DS_MOE_PREFILL_FP8=0`) sums slots in fixed
  order. Other paths (`TF_DS_LINEAR_FP8`, `ENGRAM_WKV_FP8`) have fixed per-output accumulation order
  but are also toggled to isolate.
- Draft-path and prompt-cache state can change token trajectories on sampled/temp-0.7 cells or
  cached-prefix resumes; greedy `p4`/`p5` with drafts off and cold prompts is the cleanest isolation.

## Spark test protocol (run on head; not run during preparation)

All commands on the Spark head, detached via `spark-job.sh` where long; evidence under
`runs/improvement-2026-12-20/determinism/`. Correctness probes do not need the thermal cooldown.
Never edit `.env` permanently; use per-boot env overrides and restore defaults.

1. Fresh boot with default env (`ENGRAM_WKV_FP8=1`, `TF_DS_MOE_PREFILL_FP8=1`,
   `TF_DS_LINEAR_FP8=1`, `DRAFTS=1`). Run the probe repeatedly and across boots:
   ```sh
   cd /home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks
   python3 -I tools/determinism_probe.py --repeats 20 --cases p4,p5 \
     --out runs/improvement-2026-12-20/determinism/base.json
   ```
   Also run `--parallel 4` and `--fresh-prefix` arms (record token_sha/text and cached counts).
2. Config matrix (one per boot/override, restore after):
   - `TF_DS_MOE_PREFILL_FP8=0` (deterministic bf16 MoE reference)
   - `TF_DS_LINEAR_FP8=0`
   - `ENGRAM_WKV_FP8=0`
   - `DRAFTS=0`
   - combinations if a single toggle still shows instability (e.g. `TF_DS_MOE_PREFILL_FP8=0
     TF_DS_LINEAR_FP8=0 ENGRAM_WKV_FP8=0 DRAFTS=0`).
   For each arm run `tools/determinism_probe.py --repeats 20 --cases p4,p5 --out .../arm-*.json`
   and record whether `stable` is true, the unique `token_sha` values, and `cached_tokens`.
   Compare `p4`/`p5` on the base image `79b...` too if needed (same protocol, no performance claims).
3. If instability persists with `TF_DS_MOE_PREFILL_FP8=0` but disappears with `TF_DS_LINEAR_FP8=0` or
   `ENGRAM_WKV_FP8=0`, follow that component's kernel reduction order; if `DRAFTS=0` fixes it, isolate
   the draft/verify path. If `TF_DS_MOE_PREFILL_FP8=0` stabilizes `p4`/`p5`, the root cause is the FP8
   MoE `atomicAdd` order; a practical deterministic fix would need a per-token deterministic reduction
   (slot-order accumulation) rather than atomics. Implement only if it preserves throughput and passes
   all gates; otherwise record the exact repro/root cause and leave the deterministic reference switches
   documented.
4. Gates for any deterministic-fix patch: fresh patch series apply; host `zig build test --summary all`
   23/23 steps, 652/652 tests; boot health + quantized Engram lines + no pair/memory errors; smoke,
   validate 8/8, toolcheck, needle, tool_choice none, live streamed tool call; repeated fixed-prompt
   hashes bit-identical across runs/boots; no throughput regression (sparkDash decode/prefill with
   cooldown if performance-affecting).
5. Docs check: `git grep -n 'perf/ds41-\|0090-dsv41-profile-host-timers\|0091-dsv41-engram-pinned'`
   should only find historical/evidence notes that clearly point to merged `0090` and `runs/`, not
   active-branch instructions.

## Acceptance

- Repro/root-cause note with exact evidence (`token_sha`/`text_sha`, config, boot, concurrency, cache
  state) in `runs/improvement-2026-12-20/determinism/`.
- Deterministic fix adopted only if it passes all gates and hash checks with no throughput regression;
  otherwise documented known non-determinism and deterministic reference switches.
- Docs links/current base/patch names consistent with `cf3cbaa` + `0090-dsv41-profile-engram-aio.patch`
  and the `runs/` evidence.

## Rollback

No serving behavior change from this branch unless a deterministic patch is adopted and gated; restore
image `tensorfold-dsv41:exl3-tp2-666200ce7376` and unset any per-boot overrides. Do not delete old
images, models, Engram shards, checkpoints, caches, or `runs/` evidence.
