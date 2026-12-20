# Decode multi-stream scaling — branch plan and Spark test protocol

Branch: `perf/ds41-decode-scaling` (independent from base commit `cf3cbaa`, patches
`0001`–`0090`; `develop-1214` is not used or modified by this branch).
Patch: `zig/patches/0091-dsv41-decode-scaling.patch`.

## Goal

Improve x3/x4 multi-stream decode scaling (currently limited by the 16-row round cap and
row/draft allocation) without hurting x1/x2 or t0.7 thinking cells, and make wider
`ROUND_ROWS` testable.

## What the patch / recipe changes

- `TF_DS_DECODE_TURN_ALL=1`: in the core lane `Engine.takeTurns`, a drafted stream reserves
  one row (plus forced rows) instead of `base_width` (6 rows) when selecting streams for a
  shared round. With `batch_rows` (from `ROUND_ROWS`, default 16) this lets 3–4 live streams
  share one round so `win.allocate` can spend the whole row budget across them; the default
  path (`0`/unset) is unchanged.
- Recipe `ROUND_ROWS`: `start.sh` now accepts `16..48` instead of only `16` (and forwards
  it to both ranks as `TF_DS_ROUND_ROWS` / `--round-rows`). The engine already supports
  16..48; on the pinned kit `_rowmm_parts` splits a MoE gate past the 16-row variants into
  16-row pieces (`0017`). Wider rounds also reserve `ROUND_ROWS` positions per stream extent.
- No engine arithmetic or draft policy is changed beyond the stream-selection reservation;
  outputs remain bit-identical (same per-stream tokens and verify/accept logic).

## Kit audit before wider rows (read-only on head)

The pinned kit `abe07c7d` was captured for rounds of up to 16 rows. Before testing
`ROUND_ROWS=32/48`, audit the live kit on the head (use the checkout's actual `TF_DS_KIT` /
cache path; do not assume a stale path):

```sh
python3 tools/dsv41-zig/kit/kit_variants.py audit --kit <kit_dir> --rows 32 --engine-split
```

The engine-split audit should report no missing launches (the MoE gate is covered as
16+16). For a single-launch gate past 16 rows the kit needs RB 17..32 variants built with
`tools/dsv41-zig/build_kit.sh EXTRA_ROWS=32` (see `0017`/`zig/patches/README.md`); if a new
kit pin is used, document the exact pin/rebuild and keep the old kit/image for rollback.

## Host checks done while preparing the branch (not Spark testing)

- Patch `0091` applies cleanly to a fresh `fbbc971` tree with `0001`–`0090` applied.
- Host `zig build test --summary all` on the patched tree: 23/23 steps succeeded,
  652/652 tests passed (`hosttest-w3.log` on the Pi scratch area).

## Spark test protocol (run on head; not run during preparation)

All commands on the Spark head, detached via `spark-job.sh`, evidence under
`runs/improvement-2026-12-20/decode-scaling/`. Preserve old images; never edit `.env`
permanently. Use per-boot env overrides and restore defaults after.

1. Fresh apply check + image build on head:
   ```sh
   cd /home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks
   git fetch origin && git switch perf/ds41-decode-scaling && git pull --ff-only
   export PATH="$HOME/.local/bin:$PATH"
   ENGRAM_WKV_FP8=1 PREPARE=1 ./start.sh restart   # detached via spark-job.sh
   ```
2. Boot gate: health OK, both ranks new image, quantized Engram lines, no
   `memguard`/`stall`/`pair-broken`/`DISABLED`/NCCL timeout/OOM/swap.
3. Row-budget baseline and sweep (same image, per-boot env overrides):
   - `TF_DS_DECODE_TURN_ALL=0` vs `1` with `ROUND_ROWS` unset/16.
   - `ROUND_ROWS=32` (and `48` only if the kit audit/engine split is clean) with
     `TF_DS_DECODE_TURN_ALL=0/1`.
   - Fixed-R checks: `TF_DS_FIX_K=1..4` with concurrency 1..4 (`TF_DS_FIX_K=K` pins K drafts
     per stream so rows are R=4/8/12/16 or 4*(K+1)); record round time, acceptance,
     tokens/stream-round, TTFT.
   - sparkDash decode prose/code t0 x1–x4 and prose/code t0.7 thinking x1/x4; ≥3 reps for
     sweeps, 5-rep A/B/A for any winner. Every timed wave/rep waits until both Sparks are
     <= 60 °C (`tools/sparkdash_bench.py` built-in gate; use `spark-cool.sh` before custom
     fixed-R tools). Fresh prompt salts; no cached rows; record temps/waits.
   Example:
   ```sh
   python3 -I tools/sparkdash_bench.py --suite decode \
     --decode-cells prose_t0_off,prose_t07_on,code_t0_off,code_t07_on \
     --concurrencies 1,2,3,4 --decode-reps 3 \
     --out runs/improvement-2026-12-20/decode-scaling/decode-<arm>.json \
     --markdown-out runs/improvement-2026-12-20/decode-scaling/decode-<arm>.md
   ```
4. Correctness gates: host tests (fresh clone + patches `0001`–`0091`, `zig build test
   --summary all` expect 23/23, 652/652), `smoke.py`, `validate.py` 8/8, `toolcheck.py`,
   `needle.py`, `tool_choice: none`, live streamed tool call, fixed greedy hashes against
   `666200ce7376`. Do not adopt scheduling changes that only help one cell while regressing
   x1/x2 or t0.7 thinking; verify all cells.
5. Watch memory/pool (wider `ROUND_ROWS` reserves more positions per stream) and both ranks'
   logs for memguard/stall/pair-broken/NCCL/OOM/swap.

## Acceptance

- Patch series applies; host 23/23 steps, 652/652 tests.
- Both ranks boot healthy; no pair/memory errors.
- Repeatable x3/x4 gain without x1/x2 or t0.7 thinking regression; 5-rep A/B/A confirms
  winners; fixed hashes/smoke/validate/toolcheck/needle/tool_choice/streamed tool call pass.
- If wider row kernels need kit changes, document exact kit pin/rebuild and keep rollback
  image. Save raw JSON/logs under `runs/improvement-2026-12-20/decode-scaling/`; update
  README/CHANGELOG/docs and `zig/patches/README.md` if adopted, otherwise document negative
  results.

## Rollback

Unset `TF_DS_DECODE_TURN_ALL` and leave `ROUND_ROWS` empty/16 (previous behavior), or restore
image `tensorfold-dsv41:exl3-tp2-666200ce7376`. Do not delete old images, models, Engram
shards, checkpoints, caches, or `runs/` evidence.
