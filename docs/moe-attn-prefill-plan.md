# MoE / attention prefill kernel tuning — branch plan and Spark test protocol

Branch: `perf/ds41-moe-attn-prefill` (independent from base commit `cf3cbaa`, patches
`0001`–`0090`; `develop-1214` is not used or modified by this branch).
Patch: `zig/patches/0091-dsv41-moe-attn-prefill.patch`.

## Goal

Attack the two largest prompt phases (`moe` ~31%, `attn` ~30%) with engine-side
kernel/work-order/threshold knobs beyond the already-rejected runtime switches, then
re-profile and keep only repeatable, bit-exact (or quality-evaluated) gains.

## What the patch changes

- **MoE FP8 prefill slab / work order** (`moe_prefill_fp8.cuh`, `.cu`, `.zig`):
  `gu_kernel_fp8` takes runtime `slab` and `order` arguments instead of the fixed
  `kSlabItemsFp8=32`/LIFO loop.
  - `TF_DS_MOE_SLAB=N` (1..64, default 32) sizes the L2-resident `x_rot` slab and the
    Phase-A/Phase-B slab loop; `x_rot`/`x_scale` scratch is sized from it.
  - `TF_DS_MOE_ORDER=0` (default, LIFO: hottest slots just written by Phase A first) or
    `1`/`fifo` (FIFO slot order).
  Both are scheduling-only; the per-row/per-column arithmetic and K accumulation order
  are unchanged (expected bit-identical).
- **Engram QMMA prefill tile threshold** (`engram_fp8.zig`):
  - `TF_DS_ENGRAM_QMMA_BIG_MIN=M` (default 129, matching the previous `m > 128` switch)
    chooses `qmma_big` at `m >= M`; `TF_DS_ENGRAM_QMMA_TILE=big|mid` forces one tile for
    a sweep. Both tiles use the same K order; verify fixed hashes.
- **Indexer row-split threshold** (`model.zig`): `TF_DS_IDX_SPLIT_MIN=<compressed keys>`
  overrides the indexer split threshold (`prompt.idx_split_min_comp`); the default stays
  the previous behavior (`65536` when `TF_DS_IDX_SPLIT` is unset, `0` when `TF_DS_IDX_SPLIT=1`).
  This is a selection threshold for the bit-exact `0084` indexer split; both ranks must set
  the same value (`TF_DS_*` is forwarded to both by `start.sh`).
- Defaults leave all previous paths unchanged; every knob is opt-in for same-image A/B.

## Host checks done while preparing the branch (not Spark testing)

- Patch `0091` applies cleanly to a fresh `fbbc971` tree with `0001`–`0090` applied.
- Host `zig build test --summary all` on the patched tree: 23/23 steps succeeded,
  652/652 tests passed (`hosttest-w2.log` on the Pi scratch area).
- CUDA mangled symbol for the new `gu_kernel_fp8` signature was checked with a dummy C++
  compile: `_ZN8dsv41_tc13gu_kernel_fp8ILi2ELb1ELb1EEEvPKviiiiiNS_6TablesEPKiPK4int4PiPvPffPhSB_`.

## Spark test protocol (run on head; not run during preparation)

All commands on the Spark head, detached jobs via `spark-job.sh`, evidence under
`runs/improvement-2026-12-20/moe-attn-prefill/`. Preserve old images; never edit `.env`
permanently. Use per-boot env overrides and restore defaults after.

1. Fresh apply check + image build on head:
   ```sh
   cd /home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks
   git fetch origin && git switch perf/ds41-moe-attn-prefill && git pull --ff-only
   export PATH="$HOME/.local/bin:$PATH"
   ENGRAM_WKV_FP8=1 PREPARE=1 ./start.sh restart   # detached via spark-job.sh
   ```
2. Boot gate: health OK, both ranks new image, quantized Engram lines on both ranks, no
   `memguard`/`stall`/`pair-broken`/`DISABLED`/NCCL timeout/OOM/swap.
3. Profile attribution boot (`RANK1_PROFILE=2`) on fresh-salt 128K/256K to re-capture
   `prefill_phases_ms` and `prefill_engram_ms`; stop rank 0 first, save both logs, then
   `./stop.sh`. Profile timings are attribution only, never speed claims.
4. Same-image knob sweep (A/B/A for any gain >~1%; all timed steps wait until both Sparks
   are <= 60 °C via `sparkdash_bench.py`'s built-in gate or `spark-cool.sh`; fresh UUID
   salts; require `cached_tokens=0`):
   - MoE slab/order: `TF_DS_MOE_SLAB=16,32,48,64` × `TF_DS_MOE_ORDER=0,1`; measure
     prefill 8K/32K/64K/128K (and 256K for candidates), decode non-inferior.
   - Engram QMMA: `TF_DS_ENGRAM_QMMA_TILE=mid,big`, `TF_DS_ENGRAM_QMMA_BIG_MIN=65,129,513`
     at 64K/128K/256K; check fixed hashes.
   - Indexer split threshold: `TF_DS_IDX_SPLIT_MIN=32768,65536,131072,262144` with
     `TF_DS_IDX_SPLIT=1` (or unset) at 64K/128K/256K; bit-exact selection.
   Example:
   ```sh
   python3 -I tools/sparkdash_bench.py --suite prefill --prefill-sizes 64k,128k,256k \
     --out runs/improvement-2026-12-20/moe-attn-prefill/prefill-<arm>.json \
     --markdown-out runs/improvement-2026-12-20/moe-attn-prefill/prefill-<arm>.md
   ```
5. Correctness gates: host tests (fresh clone + patches `0001`–`0091`, `zig build test
   --summary all` expect 23/23, 652/652), `smoke.py`, `validate.py` 8/8, `toolcheck.py`,
   `needle.py`, `tool_choice: none`, live streamed tool call, fixed greedy hashes against
   the `666200ce7376` baseline. If a QMMA tile or other change is lossy, run the prose/coding
   quality evaluation and document the envelope before considering it.
6. Decode regression check: sparkDash decode prose/code t0 x1–x4 (3 reps, cooldown) flat.

## Acceptance

- Patch series applies; host 23/23 steps, 652/652 tests.
- Both ranks boot healthy; no pair/memory errors; quantized Engram lines present.
- Re-profile shows a repeatable prefill gain at 4K–256K (or clear targeted gain with no
  regression elsewhere); decode flat; fixed hashes unchanged (or lossy quality gate
  documented and passed).
- Save raw JSON/logs under `runs/improvement-2026-12-20/moe-attn-prefill/`; update
  README/CHANGELOG/docs and `zig/patches/README.md` if adopted, otherwise document the
  negative result.

## Rollback

Leave all knobs unset/0 (previous behavior) or restore image
`tensorfold-dsv41:exl3-tp2-666200ce7376`. Do not delete old images, models, Engram shards,
checkpoints, caches, or `runs/` evidence.
