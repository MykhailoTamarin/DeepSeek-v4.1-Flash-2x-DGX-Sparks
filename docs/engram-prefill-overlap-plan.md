# Engram prefill overlap — branch plan and Spark test protocol

Branch: `perf/ds41-engram-prefill-overlap` (independent from the base commit `cf3cbaa`, which
contains patches `0001`–`0090`; `develop-1214` is not used or modified by this branch).
Patch: `zig/patches/0091-dsv41-engram-prefill-overlap.patch`.

## Goal

Reduce the ~157 ms/call Engram prompt read-ahead join wait seen in the `RANK1_PROFILE=2`
attribution (`prefill_engram_ms.wait`) on long prompts, and overlap Engram prompt reads with
the GPU layers, without changing prompt bits or regressing 4K–64K prefill or decode.

## What the patch changes

- `TF_DS_ENGRAM_DBLBUF=1` (with `TF_DS_ENGRAM_LEAD=1` and `ENGRAM_AIO=1`, and only for prompts
  at/above `TF_DS_ENGRAM_AIO_FROM`, default 70,000 tokens): each Engram layer gets two
  independent prefetch slots (`lead2_*`). At a chunk's start the current chunk's slot is
  retained while the next chunk starts reading into the other slot; after a layer consumes its
  current slot, the chunk two ahead starts into that freed slot. Both slots of a layer can read
  concurrently on the layer's AIO ring. Errors, joins and reset paths cover all slot threads.
- `aioGather` uses half the AIO ring per batch for packed shards (one read per row) and half the
  ring for safetensors (two reads per row), leaving the other half available to a concurrent
  gather on the same layer ring (previous packed batch used a quarter of the ring). The bytes
  and row decode are unchanged.
- Default path (`TF_DS_ENGRAM_DBLBUF` unset or `0`) keeps the previous single-slot read-ahead
  scheduling and outputs; the only shared change is the deeper AIO batch in `aioGather`.
  `TF_DS_ENGRAM_DBLBUF=1` is the experimental double-buffer arm.

No prompt math, routing, kernel arithmetic, or decode path changes. Expected bit-identical
outputs.

## Host checks done while preparing the branch (not Spark testing)

- Patch `0091` applies cleanly to a fresh `fbbc971` tree with `0001`–`0090` applied.
- Host `zig build test --summary all` on the patched tree: 23/23 steps succeeded,
  652/652 tests passed (`hosttest-w1.log` on the Pi scratch area).

## Spark test protocol (run on head; not run during preparation)

All commands run on the Spark head with detached jobs (`spark-job.sh`) and evidence under
`runs/improvement-2026-12-20/engram-prefill-overlap/`. Preserve old images; never edit `.env`
permanently. Use a per-boot env override and restore it after.

1. Fresh apply check and image build on head (branch image tag changes with patch bytes; keep
   `tensorfold-dsv41:exl3-tp2-666200ce7376` for rollback):
   ```sh
   cd /home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks
   git fetch origin && git switch perf/ds41-engram-prefill-overlap && git pull --ff-only
   export PATH="$HOME/.local/bin:$PATH"
   ENGRAM_WKV_FP8=1 PREPARE=1 ./start.sh restart   # detached via spark-job.sh
   ```
2. Boot gate: health OK, both ranks on the new image, quantized Engram lines on both ranks,
   no `memguard`/`stall`/`pair-broken`/`DISABLED`/NCCL timeout/OOM/swap lines.
3. A/B/A prefill (same image, only the env changes; restore default after):
   - Base arm: boot with `TF_DS_ENGRAM_DBLBUF=0` (or unset).
   - Test arm: boot with `TF_DS_ENGRAM_DBLBUF=1`.
   - Repeat the base arm for A/B/A.
   For every timed step wait until both Sparks are <= 60 °C (`tools/sparkdash_bench.py` has the
   built-in gate; use `spark-cool.sh` before any non-sparkdash command). Run sparkDash prefill
   64K/128K/256K with fresh UUID salts and require `cached_tokens=0`:
   ```sh
   python3 -I tools/sparkdash_bench.py --suite prefill --prefill-sizes 64k,128k,256k \
     --out runs/improvement-2026-12-20/engram-prefill-overlap/prefill-A1.json \
     --markdown-out runs/improvement-2026-12-20/engram-prefill-overlap/prefill-A1.md
   ```
   Run at least 3 repetitions per size (sparkDash repeats are 2 for 128K and 1 for 256K; run
   the command multiple times or use additional fresh boots). Also check 4K/8K/16K/32K for no
   regression.
4. Profile attribution boot (`RANK1_PROFILE=2`), 128K + 256K fresh-salt prefill; stop rank 0
   first so rank 1 prints its profile, save both logs, then `./stop.sh`. Compare
   `prefill_engram_ms.wait`/`apply`, `prefill_phases_ms.engram`, and confirm no
   `cuEventSynchronize`/`follow_refused` errors. Profile timings are attribution only, never
   speed claims.
5. Correctness gates: host tests (fresh clone + patches `0001`–`0091`, `zig build test
   --summary all` expect 23/23, 652/652), `smoke.py`, `validate.py` 8/8, `toolcheck.py`,
   `needle.py`, `tool_choice: none`, live streamed tool call, fixed greedy prompt hashes
   (compare against the `666200ce7376` baseline; expect bit-identical).
6. Decode regression check: sparkDash decode prose/code t0 x1–x4 (3 reps, cooldown) must not
   regress.

## Acceptance

- Patch series applies; host 23/23 steps, 652/652 tests.
- Both ranks boot healthy, quantized Engram lines present, no pair/memory errors.
- sparkDash A/B/A shows a repeatable cold-prefill gain at 64K–256K (especially 128K/256K),
  no 4K–64K regression, no decode regression, fixed hashes unchanged.
- Save raw JSON/logs under `runs/improvement-2026-12-20/engram-prefill-overlap/`; update
  README/CHANGELOG/docs and `zig/patches/README.md` if adopted, or document a negative result
  and leave the switch off.

## Rollback

Leave `TF_DS_ENGRAM_DBLBUF` unset or `0` (previous behavior), or restore image
`tensorfold-dsv41:exl3-tp2-666200ce7376`. Do not delete old images, models, Engram shards,
checkpoints, caches, or `runs/` evidence.

## Results — 2026-12-20 (Spark head, branch image `0221ac006bb2`)

Tested on branch `perf/ds41-engram-prefill-overlap` (`610c5a4`), patch
`zig/patches/0091-dsv41-engram-prefill-overlap.patch`, image
`tensorfold-dsv41:exl3-tp2-0221ac006bb2` (`tf.patches=0221ac006bb2`, engine `fbbc971`, kit `abe07c7d`).
Fresh patch apply and host `zig build test --summary all`: 23/23 steps, 652/652 tests passed.
Both ranks booted healthy on the branch image with quantized Engram lines and `engram-lead: on`
(`B` also logs `engram-lead: double-buffered prefetch on`), no memguard/stall/pair-broken/DISABLED/NCCL
timeout/OOM/swap lines. Evidence: `runs/improvement-2026-12-20/engram-prefill-overlap/` on the head.

A/B/A on the same image (`TF_DS_ENGRAM_DBLBUF=0` / `1` / `0`), sparkDash prefill protocol, fresh UUID
salts, `cached_tokens=0` on every row, both Sparks <= 60 C before every warmup/calibration/size/rep
(built-in gate; waits in the JSON `cooldown` fields). Each arm did a full 4K–256K run plus two extra
64K/128K/256K runs (n=3 at 4K/8K/16K/32K/256K, n=6 at 64K/128K):

| Prefill tok/s (median) | 4K | 8K | 16K | 32K | 64K | 128K | 256K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 DBLBUF=0 | 3,257.5 | 3,276.9 | 3,330.7 | 3,345.6 | 3,294.4 | 3,166.8 | 3,047.0 |
| B DBLBUF=1 | 3,217.8 | 3,241.7 | 3,312.5 | 3,329.5 | 3,288.0 | **2,927.8** | **2,739.0** |
| A2 DBLBUF=0 | 3,223.5 | 3,245.9 | 3,308.5 | 3,339.6 | 3,289.2 | 3,166.4 | 3,044.8 |
| B vs A mean | −1.1% | −1.1% | −0.2% | −0.1% | −0.1% | **−7.5%** | **−10.1%** |

TTFT regressed with B: 128K 41.6 -> 44.9 s, 256K 86.3 -> 95.9 s. Short 4K–64K is flat within the
session drift seen between A1 and A2 (B matches A2). Decode (sparkDash prose/code t0, 3 reps, x1–x4):
A1 73.8/110.1/132.9/157.5 and 117.8/150.7/166.4/162.4; B 73.8/109.6/133.1/157.5 and
117.8/150.6/166.9/161.9; A2 73.9/110.0/132.8/157.4 and 117.5/148.5/163.8/160.3 — flat within noise.

Profile (`RANK1_PROFILE=2`, 128K/256K fresh-salt prefill, rank 0 stopped first to capture rank-1
profile; profile timings are attribution only, no `cuEventSynchronize`/`follow_refused` lines):

| rank-1 profile | p0-128 (DBLBUF=0) | p1-128 (DBLBUF=1) | p1-256 (DBLBUF=1) |
| --- | ---: | ---: | ---: |
| `prefill_engram_ms.calls` | 156 | 156 | 150 |
| `prefill_engram_ms.wait` ms/call | 22.08 | **182.55** | **190.30** |
| `prefill_engram_ms.apply` ms/call | 352.31 | 333.67 | 366.41 |
| `prefill_phases_ms.engram` ms/chunk | 50.495 | **338.621** | **358.514** |
| `prefill_phases_ms.chunks` | 78 | 78 | 75 |

The double-buffer path's wait is ~8× higher and the Engram prompt phase ~6.7× higher under the same
profile: concurrent gathers on a layer's ring contend with/serialize the current chunk's read, so
overlap does not materialize and throughput drops. No prompt math changes; fixed greedy hashes:
default A2 matched the baseline 6/6 (`p1`–`p6`; p4 `6bbfd786d03f`, p5 `67ae878bd5d4`), and B's p4/p5
(`add12d485f3f`/`a49a7ca27e26`) are the other two known baseline nondeterministic outcomes.

Correctness gates: A2 default — smoke OK, validate 8/8, toolcheck OK, needle CORRECT (194,871 tok),
`tool_choice: none` (5854 = auto, no tool_calls, repeat cached 4096), live streamed tool call valid
and server healthy; B — same gates all passed (needle CORRECT, 194,871 tok, 71.2 s).

Base-image comparison (creative isolation of the shared `aioGather` half-ring packed batch change):
`IMAGE=tensorfold-dsv41:exl3-tp2-666200ce7376` (no `0091`), 3 fresh-salt 64K/128K/256K runs, gave
medians 3,303.9 / 3,174.7 / 3,049.2 tok/s vs branch A (`DBLBUF=0`, n=12/12/6) 3,292.5 / 3,166.4 /
3,045.4 tok/s — the half-ring batch change is −0.35% / −0.26% / −0.13% (neutral/slightly slower), so
it is not adopted on its own either.

Verdict: **rejected** — `TF_DS_ENGRAM_DBLBUF=1` repeatably regresses 128K/256K by −7.5%/−10.1% and
does not improve 4K–64K or decode; the shared half-ring batch change shows no gain over the base image.
Switch stays off/out of the integration branch; patch `0091` is not adopted.
