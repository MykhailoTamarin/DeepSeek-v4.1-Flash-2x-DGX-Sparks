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

## Results — 2026-12-20 (Spark head, branch image `662c3868e9ef`)

Tested on branch `perf/ds41-moe-attn-prefill` (`1ceb8b2`), patch
`zig/patches/0091-dsv41-moe-attn-prefill.patch`, image
`tensorfold-dsv41:exl3-tp2-662c3868e9ef` (`tf.patches=662c3868e9ef`, engine `fbbc971`, kit `abe07c7d`).
Fresh patch apply and host `zig build test --summary all`: 23/23 steps, 652/652 tests passed.
Both ranks booted healthy on the branch image with quantized Engram lines and `engram-lead: on`, no
memguard/stall/pair-broken/DISABLED/NCCL timeout/OOM/swap lines; head MemAvailable 8.4 GiB / worker
9.4 GiB. Evidence: `runs/improvement-2026-12-20/moe-attn-prefill/`.

Profile (`RANK1_PROFILE=2`, default knobs, `--no-warmup`, rank 0 stopped first, 0
`cuEventSynchronize`/`follow_refused` lines): 128K rank-1 `prefill_engram_ms.wait` 21.99 ms/call,
`apply` 378.24, `prefill_phases_ms` engram 52.31 / mix_attn 78.79 / attn 381.72 / gather_a 76.73 /
mix_ffn 81.10 / moe 414.74 / gather_m 80.54 ms/chunk (71 chunks); 256K wait 9.99, apply 421.47,
engram 48.55 / attn 454.44 / moe 432.32 / gather_a 78.75 / gather_m 80.19 (68 chunks); prefill 128K
3,131.7/3,158.3 tok/s, 256K 3,038.8.

### MoE slab/order sweep (same image; 2 invocations of 8K/32K/64K/128K per config; fresh salts, cached=0, <=60 C)

Medians in tok/s (n=6 at 8K/32K, n=4 at 64K/128K):

| Config | 8K | 32K | 64K | 128K | vs s32o0 |
| --- | ---: | ---: | ---: | ---: | --- |
| s16o0 | 3,217.3 | 3,298.1 | 3,257.9 | 3,137.4 | −1.2 / −1.5 / −0.9 / −0.9% |
| s16o1 | 3,217.6 | 3,262.8 | 3,249.7 | 3,143.9 | −1.2 / −2.5 / −1.2 / −0.7% |
| s32o0 (default) | 3,256.1 | 3,347.9 | 3,288.4 | 3,166.6 | baseline |
| s32o1 | 3,276.5 | 3,340.4 | 3,294.7 | 3,168.7 | +0.6 / −0.2 / +0.2 / +0.1% |
| **s48o0** | **3,297.4** | **3,369.0** | **3,320.5** | **3,200.5** | **+1.3 / +0.6 / +1.0 / +1.1%** |
| s48o1 | 3,286.9 | 3,360.4 | 3,313.2 | 3,190.4 | +0.9 / +0.4 / +0.8 / +0.8% |
| s64o0 | 3,291.8 | 3,358.7 | 3,310.0 | 3,181.9 | +1.1 / +0.3 / +0.7 / +0.5% |
| s64o1 | 3,285.7 | 3,319.9 | 3,301.1 | 3,180.1 | +0.9 / −0.8 / +0.4 / +0.4% |

`TF_DS_MOE_SLAB=48` with the default LIFO order (`TF_DS_MOE_ORDER=0`) is the repeatable winner:
+0.6…+1.3% across 8K–128K with low within-config CV (0.6-0.9%), while slab16 regresses ~1% and
FIFO order is neutral/slightly worse. Candidate promoted to A/B/A with default at 64K/128K/256K
(below).

### Engram QMMA tile sweep (3 invocations of 64K/128K/256K per config; n=6 at 64K/128K, n=3 at 256K)

| Config | 64K | 128K | 256K | vs base |
| --- | ---: | ---: | ---: | --- |
| base (default 129) | 3,294.8 | 3,169.6 | 3,047.3 | baseline |
| `TILE=mid` | 3,292.6 | 3,165.8 | 3,039.5 | −0.1 / −0.1 / −0.3% |
| `TILE=big` | 3,292.6 | 3,169.9 | 3,048.8 | −0.1 / +0.0 / +0.1% |
| `BIG_MIN=65` | 3,289.2 | 3,164.9 | 3,045.2 | −0.2 / −0.2 / −0.1% |
| `BIG_MIN=513` | 3,286.0 | 3,164.0 | 3,041.5 | −0.3 / −0.2 / −0.2% |

All QMMA tile/threshold variants are neutral or slightly slower; no tile/threshold change adopted.
(Since the alternatives are not better, the lossy-vs-bitexact quality question does not arise for a
promoted tile change; the default path is unchanged.)

### Indexer split threshold sweep (3 invocations of 64K/128K/256K per config; `TF_DS_IDX_SPLIT=1`)

| `IDX_SPLIT_MIN` | 64K | 128K | 256K | vs base |
| --- | ---: | ---: | ---: | --- |
| base (threshold 0, split every eligible chunk) | 3,294.8 | 3,169.6 | 3,047.3 | baseline |
| 32,768 | 3,217.9 | 3,127.3 | 3,025.1 | −2.3 / −1.3 / −0.7% |
| 65,536 | 3,216.8 | 3,019.4 | 2,976.7 | −2.4 / −4.7 / −2.3% |
| 131,072 | 3,211.8 | 3,007.7 | 2,789.0 | −2.5 / −5.1 / −8.5% |
| 262,144 | 3,214.6 | 3,010.7 | 2,787.2 | −2.4 / −5.0 / −8.5% |

Every raised threshold is worse (the default `TF_DS_IDX_SPLIT=1` splits every eligible chunk and is
best); no change adopted.

### A/B/A of `TF_DS_MOE_SLAB=48` vs default (fresh boots D1 / S / D2; 3 invocations per arm)

Each arm ran a full 4K–256K prefill plus two extra 64K/128K/256K runs (n=3 at 4K–32K/256K, n=6
at 64K/128K; fresh salts, cached=0, <=60 C gate), with 3-rep decode prose/code t0 x1–x4 on D1 and S:

| Prefill tok/s (median) | 4K | 8K | 16K | 32K | 64K | 128K | 256K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 default | 3,270.0 | 3,244.6 | 3,336.3 | 3,345.7 | 3,293.4 | 3,163.4 | 3,042.1 |
| S `SLAB=48` | 3,262.7 | 3,274.9 | 3,330.1 | 3,356.5 | 3,305.3 | 3,184.6 | 3,060.2 |
| D2 default | 3,251.2 | 3,267.2 | 3,321.9 | 3,344.5 | 3,298.4 | 3,170.8 | 3,050.2 |
| S vs mean(D1,D2) | +0.06% | **+0.58%** | +0.03% | +0.34% | +0.29% | **+0.55%** | **+0.46%** |

Decode prose t0 x1–x4: D1 74.0/110.1/133.2/157.6, S 73.8/109.9/132.6/157.6; code t0: D1
114.7/150.2/162.8/161.6 (x1/x3 low outliers vs prior 117.8/166.4), S 117.5/150.8/166.4/161.6 —
slab48 is flat/equal to default on decode, no regression. The sweep (n=4-6) and A/B/A agree in sign
across 8K–256K (+0.3–1.3%, low CV); 4K/16K are unchanged within noise.

Correctness gates on slab48 (`TF_DS_MOE_SLAB=48`, `run_gates.sh` + second hash run): smoke OK,
validate 8/8, toolcheck OK, needle CORRECT (194,871 tok, prefill 63.4 s), `tool_choice: none`
(5854 = auto, no tool_calls, repeat cached 4096), live streamed tool call valid and server healthy;
fixed greedy hashes p1–p3/p6 match baseline, p4 `add12d485f3f` is a known baseline nondeterministic
outcome (the other is `6bbfd786d03f`), p5 `67ae878bd5d4`; two consecutive hash runs were identical.
No pair/memory/log errors on the slab48 boot (`moe-attn-prefill/bootcheck.txt` `S48-gates`).

**Verdict: adopt the bit-exact MoE FP8 prefill slab change alone, as slab 48** (no `ORDER` knob,
no QMMA tile/threshold change, no `IDX_SPLIT_MIN` change). In the integration tree it is a clean
two-line constant change (`kSlabItemsFp8` 32 -> 48 in `moe_prefill_fp8.cuh` and
`moe_prefill_fp8.zig`) rather than the sweep's runtime-arg patch. Rejected parts of this branch stay
on the branch only; evidence under `runs/improvement-2026-12-20/moe-attn-prefill/`.
