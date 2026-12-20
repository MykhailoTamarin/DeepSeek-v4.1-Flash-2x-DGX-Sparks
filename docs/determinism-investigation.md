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

## Results — 2026-12-20 (Spark head, base image `666200ce7376`)

All runs on the head against the live base image `tensorfold-dsv41:exl3-tp2-666200ce7376`
(`tf.patches=666200ce7376`, engine `fbbc971`, kit `abe07c7d`); raw JSON/logs under
`runs/improvement-2026-12-20/determinism/` on the head (correctness probes, no thermal gate needed).
Every request had `cached_tokens=0` in all arms (180 requests across the serial/parallel/fresh arms
and 80 per matrix arm); `--fresh-prefix` gave unique prompts and hence unique outputs as expected,
with `cached_tokens=0`.

**Baseline nondeterminism (default env: `ENGRAM_WKV_FP8=1`, `TF_DS_MOE_PREFILL_FP8=1`,
`TF_DS_LINEAR_FP8=1`, `DRAFTS=1`), reproduced across three fresh boots:**

| Arm | p4 | p5 |
| --- | --- | --- |
| boot1 serial (20) | `add12d485f3f` 12 tok ×19, `6bbfd786d03f` 11 tok ×1 | `67ae878bd5d4` 128 tok ×14, `a49a7ca27e26` 128 tok ×6 |
| boot1 parallel 4 (80) | `add12d48` ×60, `6bbfd786` ×20 | `67ae878b` ×61, `a49a7ca2` ×19 |
| boot2 serial (20) | `6bbfd786` ×13, `add12d48` ×7 | `67ae878b` ×17, `a49a7ca2` ×3 |
| boot3 serial (20) | `6bbfd786` ×11, `add12d48` ×9 | `67ae878b` ×16, `a49a7ca2` ×4 |

The two outcomes for each prompt are fixed, but which one appears varies run to run and its
proportion varies by boot/concurrency (p4 1/20..20/80; p5 3/20..19/80).

**Config matrix (one fresh boot per arm, 20 serial repeats p4,p5):**

| Arm (per-boot override) | stable | p4 unique token_sha | p5 unique token_sha |
| --- | --- | --- | --- |
| `TF_DS_MOE_PREFILL_FP8=0` | yes | 1 (`6bbfd786`, 11 tok) | 1 (`9c733e24`, 77 tok) |
| `TF_DS_LINEAR_FP8=0` | yes | 1 (`6bbfd786`) | 1 (`b88647bf`, 29 tok) |
| `ENGRAM_WKV_FP8=0` | yes | 1 (`6bbfd786`) | 1 (`bc25a4ff`, 20 tok) |
| `DRAFTS=0` | **no** | 2 (`add12d48` ×14, `6bbfd786` ×6) | 2 (`67ae878b` ×17, `a49a7ca2` ×3) |
| MoE+linear+Engram FP8 off (`DRAFTS=0`) | yes | 1 (`6bbfd786`) | 1 (`f13dfbee`, 59 tok) |
| MoE+linear+Engram FP8 off (`DRAFTS=1`) | yes | 1 (`6bbfd786`) | 1 (`f13dfbee`) |
| **only MoE FP8 on** (`LINEAR=0`, `ENGRAM=0`) | **no** | 1 (`6bbfd786`) | 2 (`b88647bf` ×19, `625e7b12` ×1) |
| only linear FP8 on (`MOE=0`, `ENGRAM=0`) | yes | 1 (`6bbfd786`) | 1 (`73b1e758`) |
| only Engram FP8 on (`MOE=0`, `LINEAR=0`) | yes | 1 (`6bbfd786`) | 1 (`0c03430b`) |
| `TF_DS_MOE_PREFILL_FP8=0`, parallel 4 (80) | yes | 1 (`6bbfd786` ×80) | 1 (`9c733e24` ×80) |

**Root cause — FP8 routed-MoE prefill output accumulation order.** In `zig/kernels/cuda/moe_prefill_fp8.cuh`,
`dn_kernel_fp8` computes each routed expert's down projection and merges it into the shared fp32 output
with `atomic_add4` (`atomicAdd` on `float4`/`float`) at the token row. Expert-group items/CTAs can finish
in any order, so the fp32 sum over a token's expert slots is non-associative and its low bits vary run
to run. This is the only non-deterministic floating-point reduction in the prompt path (`dense_fp8.cu`
and `engram_fp8.cu` have no floating atomics; their tile/K order is fixed). Evidence:

- `DRAFTS=0` stays unstable (same two outcomes) — the draft/verify path is not the cause.
- `only_moe` (only FP8 MoE on; linear, Engram and drafts off/bf16) is still unstable on p5 — FP8 MoE
  alone is sufficient.
- `TF_DS_MOE_PREFILL_FP8=0` is stable 20/20 serial and 80/80 parallel 4; all-FP8-off is stable too.
- Turning off `TF_DS_LINEAR_FP8` or `ENGRAM_WKV_FP8` alone also makes these two specific prompts stable
  because it shifts the logits/margins enough that the MoE rounding difference no longer flips a token;
  it does not make the FP8 MoE kernel deterministic.

**Deterministic fix decision:** not implemented on this branch. A deterministic FP8 MoE reduction needs
per-slot partials (a `[rows*slots, hidden]` fp32/bf16 scratch, written by the down kernel and summed in a
fixed slot order by a second pass kernel) or one CTA per token; that adds a new CUDA kernel, a large
per-chunk scratch buffer (e.g. rows × slots × hidden × 4 bytes at 4,096 rows) and an extra memory pass per
MoE layer, so it cannot be shown to have zero throughput regression within this branch's scope. The
deterministic reference is `TF_DS_MOE_PREFILL_FP8=0` (bf16 MoE, fixed slot-order sum). The default FP8 MoE
path remains as-is; this known run-to-run nondeterminism on borderline prompts is documented rather than
hidden. No serving behavior change is kept from this branch: only the docs cleanup and
`tools/determinism_probe.py` are adopted into the integration branch.
