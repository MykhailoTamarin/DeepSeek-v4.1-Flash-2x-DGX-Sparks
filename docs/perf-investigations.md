# Performance investigations (prefill / decode)

Historical investigation for the closed `perf/ds41-perf-investigations` experiment (base commit `9a6a8d5`).
Adopted patch: `zig/patches/0089-dsv41-engram-bf16-exchange.patch`, always on; evidence under
`runs/perf-investigations-2026-12-19/` on the Spark head.

## Instrumentation and method

- `tools/sparkdash_bench.py` and `tools/bench.py` now capture the stream's final top-level `speculative`
  and `tensorfold` blocks. Every sparkDash decode wave records `drafted`, `accepted`,
  `accepted_over_drafted`, `rounds` and `tokens_per_round` (previously `accepted_over_drafted` was
  `None` because streaming sends the draft counters outside `tensorfold`).
- Every timed prefill/decode benchmark was run on the Spark head with the sparkDash protocol
  (`MiaAI-Lab/sparkDash` `1a728d0`) and the built-in ≤60 °C cooldown on both Sparks before every
  warmup, calibration, size, cell, wave or repetition. Artifacts are in
  `runs/perf-investigations-2026-12-19/` on the Spark head.
- To isolate kernel cost from greedy token-trajectory variation, fixed-draft rounds used
  `TF_DS_FIX_K=3` with concurrency 1/2/3/4 (exactly R=4/8/12/16 rows per round) and measured
  per-round latency as wave duration / shared rounds.

## Controlled FP8 Engram A/B (image `a99e3824e415`, same image, `ENGRAM_WKV_FP8=1` vs `0`)

Full sparkDash decode (5 reps) and prefill (sparkDash repeats, fresh UUID salts, `cached=0` all):

| Decode aggregate tok/s (temp 0, thinking off) | x1 | x2 | x3 | x4 |
| --- | ---: | ---: | ---: | ---: |
| Prose, FP8 on | 74.4 | 110.7 | 133.8 | 158.2 |
| Prose, FP8 off | 73.7 | 99.8 | 120.1 | 142.5 |
| Delta | +0.9% | +11.0% | +11.4% | +11.0% |
| Code, FP8 on | 118.7 | 151.7 | 166.9 | 164.6 |
| Code, FP8 off | 114.9 | 148.8 | 163.7 | 164.9 |
| Delta | +3.3% | +2.0% | +1.9% | −0.2% |

- Prose/code temperature 0.7 thinking-on cells are stochastic (different token paths and draft
  acceptance); their medians were mixed (−9% to +3%) and are not a clean kernel comparison.
- Fixed-R per-round latency (ms) isolated the kernel: BF16 (`ENGRAM_WKV_FP8=0`) vs FP8
  (`=1`) was 42.83 vs 42.58 (R4), 61.69 vs 60.66 (R8), 80.41 vs 79.48 (R12), 94.67 vs 93.96 (R16):
  FP8 is consistently ~0.3–1.0 ms faster per round.
- Prefill was flat within noise on this run: 4K +0.5%, 16K −1.1%, 128K +0.2%, 256K −0.1%; the 64K
  FP8-on median (2,856.8) was skewed by one 2,856/3,200 tok/s sample pair.

## Profile (`RANK1_PROFILE=2` on `a99e3824e415`)

Workload: `code_t0_off` ×4 (2 reps), then 128K + 256K fresh-salt prefill. Profile-instrumented
numbers are for attribution, not timing (plus syncs).

- Rank-1 decode: `follow_profile` over 307 rounds = **71.70 ms forward + 23.61 ms enqueue** per
  shared round (95.3 ms; normal code t0 x4 round time is ~94–96 ms). The rank-1 round phase timer
  emitted `cuEventSynchronize: CUDA_ERROR_INVALID_VALUE` / `follow_refused: CudaFailed` on graph
  rounds in this image (307 counts); requests still completed and the prefill phase timer was valid.
- Rank-1 prefill (`chunks=155`), average per chunk: `moe` 399.7 ms (31.3%), `attn` 381.7 ms (29.9%),
  `engram` 183.4 ms (14.4%), `gather_a` 79.0 ms (6.2%), `gather_m` 81.6 ms (6.4%), `mix_attn`
  73.6 ms (5.8%), `mix_ffn` 76.2 ms (6.0%), `embed` 0.76 ms, `head` 0.15 ms. Total ≈1,276 ms/chunk.
- Engram stage averages (`prefill_engram_ms`, 310 calls = 2 layers × 155 chunks): upload 0.49 ms,
  `mm` 6.19 ms, **exchange 16.50 ms**, gate 6.43 ms (rows ≈0). The gap between the `engram` phase
  timer (183.4 ms/chunk) and the two stage sums (≈59 ms/chunk) is host/read-ahead/overlap time not
  attributed by the stage syncs.
- Engram exchange was the largest stage inside Engram; this motivated the bit-identical BF16
  exchange below.

## Evaluated decode kernel variants (not adopted)

The experimental image exposed small-M QMMA, L2 cache-policy and wide-tile decode variants. Fixed-R
per-round latency (ms):

| Variant | R4 | R8 | R12 | R16 |
| --- | ---: | ---: | ---: | ---: |
| Current scalar FP8 | 42.58 | 60.66 | 79.48 | 93.96 |
| Small-M QMMA (`QMMA_R=1`) | 42.11 | 61.06 | 78.67 | 93.85 |
| Wide-tile valid kernels (R8/12/16) | — | 60.49 | 79.54 | 93.73 |
| BF16 path (`ENGRAM_WKV_FP8=0`) | 42.83 | 61.69 | 80.41 | 94.67 |

All FP8 variants are within noise of the current scalar decode kernel; small-M QMMA also adds X
quantization (lossy). L2 `evict_first` vs normal caching vs `evict_last` was neutral on sparkDash
3-rep subsets (e.g. evict_last prose 74.5/110.6/158.3, code 118.8/152.1/163.6 at x1/x2/x4). The
current decode kernel and `L2::evict_first` stay.

## Evaluated prefill runtime switches (not adopted)

- `TF_FILL_CHUNKS=0 TF_FILL_FIRST=0 TF_FILL_CUT_IN=0` (no pieces): 64K/128K/256K
  3,159.3 / 3,019.2 / 2,865.7 vs baseline 3,175.5 / 2,999.4 / 2,875.4 tok/s — neutral.
- `TF_DS_ENGRAM_LEAD=1`: 64K/128K/256K 3,190.3 / 3,037.5 / 2,878.7 vs baseline
  3,175.5 / 2,999.4 / 2,875.4 — about +0.5% / +0.7% mean / +0.1%, near noise; left off.

## Adopted: bit-identical BF16 Engram exchange (`0089`)

`engramApply` projects `.engram.wkv` to a bf16 result (`ch.plain_tmp`) and widens it to fp32 before
the rank exchange; each rank's exchanged value is already bf16-exact. `0089` keeps the projection in
bf16 and exchanges bf16 (half the bytes) instead of fp32, then sums the two bf16 partials in fp32
and rounds to bf16 with the new `tf_ds_add2_bf16_b16_kernel` / `tf_ds_add2_bf16_b16_gather_kernel`
(same `peer` rank order, same `bf16(float(g0) + float(g1))` bits as `tf_ds_add2_bf16_kernel`). It
also removes the bf16→f32 widening of the projection. It applies to both Engram paths (`plain` and
`fp8`) on TP2 and both the dedup (`gatherRows`/`allGatherInPlace` bf16) and full-projection paths;
the 2D split path is unchanged.

Spark A/B/A prefill on image `4ab53f7521f6` (gated experiment; default-on image `79b541ef974c`),
sparkDash protocol, ≤60 °C cooldown, fresh salts, `cached=0`:

| Prefill tok/s | 64K | 128K | 256K |
| --- | ---: | ---: | ---: |
| Baseline run 1 | 3,142.5 | 3,038.6 | 2,876.9 |
| BF16 exchange | **3,254.6** | **3,093.5** | **2,935.9** |
| Baseline run 2 | 3,205.0 | 2,989.2 | 2,878.1 |
| Exchange vs baseline mean | **+2.5%** | **+2.6%** | **+2.0%** |

Greedy fixed-prompt response hashes were byte-identical with exchange off vs on, including a
repeated-prompt prompt that exercises the 4-gram dedup path. Final image checks: smoke, validate
(8/8), toolcheck, needle 194,871 tokens CORRECT, `tool_choice: none`, live streamed tool call,
host `zig build test` (652/652).


## Final full sparkDash run (image `79b541ef974c`)

Prefill 4K/8K/16K/32K/64K/128K/256K: **3,240.3 / 3,242.9 / 3,316.3 / 3,327.1 / 3,245.9 / 3,087.7 / 2,920.1 tok/s**
(TTFT 1.45/2.71/5.12/10.03/20.37/42.63/89.95 s), versus the previous README table (+0.7/+1.1/+2.0/+4.9/+4.0/+2.9/+4.8%
tok/s; TTFT −1.4…−4.7%). Decode aggregate tok/s at 1/2/3/4 streams: prose t0 72.5/110.2/131.6/157.5, prose t0.7
thinking 61.9/84.4/100.6/113.0, code t0 118.3/151.5/166.7/162.0, code t0.7 thinking 67.6/95.6/111.1/121.8 (the
exchange patch is prefill-only; decode changes are run-to-run noise). Raw receipt:
`runs/perf-investigations-2026-12-19/final-sparkdash-readme.{json,md,log}` on the Spark head.
