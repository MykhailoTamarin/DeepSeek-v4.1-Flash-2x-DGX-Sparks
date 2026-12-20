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
