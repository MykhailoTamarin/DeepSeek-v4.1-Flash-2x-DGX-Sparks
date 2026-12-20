# Prefill runtime-knob sweep plan (closed experiment; merged into `0090`)

Historical plan/results for the closed prefill-knob sweep experiment (base commit `1b143ea`; no
engine patch on that experiment branch). The adopted threshold is merged in the tree as
`zig/patches/0090-dsv41-profile-engram-aio.patch` (base commit `cf3cbaa`); evidence is under
`runs/perf-followup-2026-12-19/b2-*` on the Spark head. The experiment booted the base image
`tensorfold-dsv41:exl3-tp2-79b541ef974c` and swept existing engine knobs via environment
overrides. Any new winner belongs on a new feature branch from the current base, not on the
closed branch name.

## Goal

Close remaining long-context prefill gaps after `0089` (BF16 Engram exchange): final sparkDash
prefill is 3,240.3 / 3,242.9 / 3,316.3 / 3,327.1 / 3,245.9 / 3,087.7 / 2,920.1 tok/s at
4K–256K (still ~10% below 16K/32K peak at 256K). Profile shares on the previous image:
`moe` 31.3%, `attn` 29.9%, `engram` 14.4% (exchange now halved), gathers 12.6%, mixes 11.7%;
Engram phase had an unexplained wait/apply gap; the profile instrumentation for it is merged in
`0090-dsv41-profile-engram-aio.patch` (see `docs/perf-followup-plan.md`).

## Knobs to sweep (all existing `TF_DS_*`/`TF_FILL_*` env vars; start.sh forwards them to both ranks)

| Group | Env | Default | What to test |
| --- | --- | --- | --- |
| Prompt GEMM routing | `TF_DS_PROMPT_GEMM_ROWS` | 128 | 16, 32, 64, 128 (chunks over threshold use prefill GEMM; below use grouped linear) |
| Prompt decode-window routing | `TF_DS_PROMPT_WINDOW_ROWS` | 64 | 64, 96, 128 (small chunks use MoE decode window) |
| Plain linear padding | `TF_DS_PLAIN_ROWS` | 16 | 0, 8, 16 (bits may change with 0; check quality/hashes) |
| Pass chunking | `TF_DS_PASS_ROWS`, `TF_DS_PASS_FROM` | 4096, 8192 | `PASS_ROWS=2048` vs 4096; `PASS_FROM=0/8192/16384/32768` |
| Engram reads | `ENGRAM_AIO`, `TF_DS_ENGRAM_LEAD` | 0, off | `ENGRAM_AIO=1`, `TF_DS_ENGRAM_LEAD=1` (retest with 0089) |
| Engram dedup | `TF_DS_ENGRAM_DEDUP` | 1 | 0 vs 1 (filler prompts vs repeated prompts) |
| Indexer split | `TF_DS_IDX_SPLIT` | 1 | 0, 1, unset (threshold) |
| L2 prefetch | `PREFETCH` (`TF_DS_L2_PREFETCH`) | 1 | 0 vs 1 |
| Prompt scratch alias | `PROMPT_ALIAS` (`TF_DS_PROMPT_ALIAS`) | 1 | 0 vs 1 (memory/scratch layout; bits unchanged) |
| Prompt pieces/interleave | `TF_FILL_CHUNKS`, `TF_FILL_FIRST`, `TF_FILL_CUT_IN`, `TF_DS_PREFILL_SLICE`, `TF_DS_PREFILL_INTERLEAVE_MS` | 1, 1, 8192, unset, 250 | `TF_FILL_CHUNKS=0/1/2/4`, `TF_FILL_FIRST=1/2/4`, `TF_FILL_CUT_IN=8192/0`, `TF_DS_PREFILL_SLICE=1/4/8` with interleave; watch single-stream prefill throughput and concurrent service |
| Engram FP8 / gate | `ENGRAM_WKV_FP8`, `TF_DS_ENGRAM_BF16_EXCH` (no switch now) | 1, always on | `ENGRAM_WKV_FP8=0` reference; `0089` is always on in this base |
| Draft/round cost (decode regression check) | `TF_DS_ROUND_MS`, `TF_DS_DRAFT_SLACK` (needs scheduling branch patch) | served table | Only if also measuring decode; keep decode unchanged on this branch |

Notes:
- Some knobs are bit-affecting (`TF_DS_PROMPT_GEMM_ROWS`, `TF_DS_PROMPT_WINDOW_ROWS`,
  `TF_DS_PLAIN_ROWS`, `TF_DS_IDX_SPLIT` unset/0) per engine docs; run fixed greedy prompt hashes
  and `validate.py`/`smoke.py` before adopting.
- Do not change `.env` permanently; export per boot. Preserve old images/evidence; old final image
  `79b...` kept for rollback.

## Phase 0 — baseline and boot

- Boot baseline with default `.env` (no extra overrides), health OK, record image/commit.
- Use sparkDash prefill protocol with fresh UUID salts and <=60 °C cooldown before every
  warmup/calibration/size/rep:
  ```bash
  python3 -I tools/sparkdash_bench.py --suite prefill \
    --prefill-sizes 64k,128k,256k \
    --out runs/perf-followup-2026-12-19/pf-base.json \
    --markdown-out runs/perf-followup-2026-12-19/pf-base.md
  ```
  Baseline on `79b...`: 64K 3,245.9; 128K 3,087.7; 256K 2,920.1 tok/s (TTFT 20.37/42.63/89.95 s;
  full table in README).

## Phase 1 — sweep order (highest expected value first)

1. **Engram read/lead with 0089**: `TF_DS_ENGRAM_LEAD=1`, `ENGRAM_AIO=1`, and both; prefill 64K/128K/256K.
2. **Chunking/pieces**: `TF_DS_PASS_ROWS=2048`, `PASS_FROM=0/16384`, `TF_FILL_CHUNKS=0/2/4`,
   `TF_FILL_FIRST=1/2/4`; watch both throughput and service latency (a short concurrent request
   during long prefill is the responsiveness check; not timed benchmark).
3. **Prompt routing**: `TF_DS_PROMPT_GEMM_ROWS=16/32/64`, `TF_DS_PROMPT_WINDOW_ROWS=64/96/128`,
   `TF_DS_PLAIN_ROWS=0/8/16`; measure 4K/8K/16K/32K/128K and fixed hashes.
4. **Prefetch/alias/indexer/dedup**: `PREFETCH=0`, `PROMPT_ALIAS=0`, `TF_DS_IDX_SPLIT=0`,
   `TF_DS_ENGRAM_DEDUP=0`; mostly regression guards; measure 64K/128K/256K.
5. **Interleave/slices**: `TF_DS_PREFILL_SLICE=1/4/8` with `PREFILL_INTERLEAVE_MS=250` (only if
   serving latency matters; single-stream throughput may drop).

For each candidate use A/B/A if a gain >~1% appears, with 3–5 repeats on 128K/256K (sparkDash
repeats are 2 for 128K and 1 for 256K; run the command twice or use multiple boots for A/B/A) and
record temperatures/waits. Discard cached rows (`cached_tokens` must be 0).

## Phase 2 — promote winners / report

- If a runtime knob wins consistently, update its default in `scripts/config.sh`, `.env.example`,
  `start.sh` validation/forwarding if needed, docs/tests, and commit on this branch; rebuild/start
  final image and run all gates below.
- If a code change is needed (e.g., preserving Engram read-ahead across pieces or overlapping
  exchange/gate), implement it on a new feature branch from the current base (the old experiment
  branches are closed), document the patch, and benchmark A/B/A.
- Save evidence under `runs/perf-followup-2026-12-19/` on Spark head; never delete old `runs/`
  evidence, images, models, checkpoints, caches.

## Acceptance gates

- Patch series (if any new patch) applies to fresh `fbbc971`; host `zig build test` 23/23 steps,
  652/652 tests.
- Both ranks boot/health OK; no `DISABLED`/memguard/stall/pair-broken/NCCL/OOM.
- `smoke.py`, `validate.py` 8/8, `toolcheck.py`, `needle.py`, `tool_choice: none`, live streamed
  tool call pass; fixed greedy prompt hashes checked for bit-affecting knobs.
- sparkDash-protocol A/B/A with <=60 °C cooldown shows repeatable prefill gain and no decode
  regression; update README/CHANGELOG/docs; leave final image running; commit/push only this branch
  unless explicitly allowed to merge.


## Results — 2026-12-19/20 sweep on image `tensorfold-dsv41:exl3-tp2-79b541ef974c` (base series + `0089`)

All runs used `tools/sparkdash_bench.py` prefill protocol with fresh UUID salts (`cached_tokens=0` on every
row) and the built-in both-Sparks <=60 °C cooldown before every warmup/calibration/size/rep. Evidence:
`runs/perf-followup-2026-12-19/b2-*.json|md|log` on the Spark head. Baseline from the README (same image):
prefill 4K/8K/16K/32K/64K/128K/256K = 3,240.3 / 3,242.9 / 3,316.3 / 3,327.1 / 3,245.9 / 3,087.7 / 2,920.1 tok/s.

| Group | Config | Result vs baseline |
| --- | --- | --- |
| Engram reads | `ENGRAM_AIO=1` | 64K 3,245 (-0.02%), 128K 3,103 (+0.5%), 256K 2,941 (+0.7%) |
| Engram reads | `ENGRAM_AIO=1 TF_DS_ENGRAM_LEAD=1` | 64K 3,230 (-0.5%), 128K 3,173 (+2.8%), 256K 3,052 (+4.5%) |
| Engram reads | B config, short prompts | **regression** 4K 3,036 (-6.3%), 8K 2,892 (-10.8%), 16K 3,034 (-8.5%), 32K 3,191 (-4.1%) |
| Engram reads | `ENGRAM_AIO=1` alone, short prompts | 4K 3,000 (-7.4%), 8K 3,103 (-4.3%), 16K 3,159 (-4.7%), 32K 3,193 (-4.0%) |
| Chunking | `TF_DS_PASS_ROWS=2048` | 64K 3,190 (-1.7%), 128K 3,053 (-1.1%) |
| Chunking | `TF_DS_PASS_FROM=0` | 64K 3,258 (+0.4%), 128K 3,089 (+0.05%) |
| Chunking | `TF_DS_PASS_FROM=16384` | 64K 3,245 (-0.03%), 128K 3,097 (+0.3%) |
| Pieces | `TF_FILL_CHUNKS=0` | 64K 3,258 (+0.4%), 128K 3,103 (+0.5%) |
| Pieces | `TF_FILL_CHUNKS=2` | 64K 3,263 (+0.5%), 128K 3,098 (+0.3%) |
| Pieces | `TF_FILL_CHUNKS=4` | 64K 3,250 (+0.2%), 128K 3,087 (-0.05%) |
| Routing | `TF_DS_PROMPT_GEMM_ROWS=16` | 4K/8K/16K/32K +0.3/+0.2/0.0/0.0% (bit-affecting) |
| Routing | `TF_DS_PROMPT_GEMM_ROWS=32` | +0.8/+1.1/+0.05/+0.6% (within noise, bit-affecting) |
| Routing | `TF_DS_PROMPT_GEMM_ROWS=64` | +0.4/+0.6/-0.2/+0.2% |
| Routing | `TF_DS_PROMPT_WINDOW_ROWS=64` | +0.4/+0.9/-0.7/0.0% |
| Routing | `TF_DS_PROMPT_WINDOW_ROWS=96` | +0.9/+1.0/-1.0/+0.4% |
| Routing | `TF_DS_PLAIN_ROWS=0` | -2.1/-0.1/-1.1/-0.3% |
| Routing | `TF_DS_PLAIN_ROWS=8` | +1.1/+0.7/0.0/-0.6% |
| Misc | `PREFETCH=0` | 64K 3,181 (-2.0%), 128K 3,038 (-1.6%) |
| Misc | `PROMPT_ALIAS=0` | 64K 3,246 (0.0%), 128K 3,044 (-1.4%) |
| Misc | `TF_DS_IDX_SPLIT=0` | 64K 3,216 (-0.9%), 128K 2,966 (-4.0%) |
| Misc | `TF_DS_ENGRAM_DEDUP=0` | 64K 3,286 (+1.2%), 128K 3,111 (+0.8%) (filler has no repeated 4-grams; noise) |
| Slices | `TF_DS_PREFILL_SLICE=4` + 250 ms interleave | 64K 3,284 (+1.2%, single size, no concurrent streams) |

### Confirmation and adoption

A/B/A (two boots each arm, 64K/128K/256K): base 3,276.6/3,094.2/2,933.6 and 3,257.5/3,109.6/2,945.0;
`ENGRAM_AIO=1 TF_DS_ENGRAM_LEAD=1` 3,223.2/3,160.1/3,040.8 and 3,221.2/3,159.1/3,043.2. Reported short-prompt
regression ruled out adopting AIO/LEAD unconditionally.

**Adopted:** `zig/patches/0090-dsv41-profile-engram-aio.patch` makes the prompt AIO ring and
`TF_DS_ENGRAM_LEAD` apply only from `TF_DS_ENGRAM_AIO_FROM` prompt tokens (default 70,000 in the engine and recipe,
splitting 64K from 128K; an earlier 98,304 engine default was higher than the measured 128K sequence length in the
engine's open path, so the final integration patch uses 70,000). Shorter prompts keep the reader pool, so the 4K-64K numbers stay at the
baseline while 128K/256K keep the LEAD gain. `ENGRAM_AIO=1`, `TF_DS_ENGRAM_LEAD=1` and `TF_DS_ENGRAM_AIO_FROM=70000`
are the new recipe defaults (`scripts/config.sh`, `.env.example`).

Pre-consolidation branch image `tensorfold-dsv41:exl3-tp2-873a70762c53` (base `79b...` + the
branch-local threshold patch, before it was consolidated into `0090-dsv41-profile-engram-aio.patch`
on base `cf3cbaa`), host tests 23/23 steps, 652/652 tests; boot OK, both ranks 2× `engram wkv: quantized`,
`engram-lead: on`; no
memguard/stall/pair-broken/DISABLED/NCCL/OOM. Correctness: smoke OK, validate 8/8, toolcheck OK, needle CORRECT
(194,871 tok, 63.6 s), `tool_choice: none` (5854 prompt tokens, repeat cached 4096), live streamed tool call valid,
fixed greedy hashes identical to `79b...` (6/6; one short case is run-to-run nondeterministic on the base image
too). Prefill on the final recipe config: 4K 3,251.9, 16K 3,331.3, 64K 3,299.1, 128K 3,169.9 tok/s (+0.3/+0.4/+1.0/+2.4%
vs the 12-19 baseline; 256K from the same LEAD path +3.5% in A/B/A). Decode (3-rep) prose t0 73.8/109.9/132.6/157.4,
code t0 117.8/151.1/166.4/161.7 tok/s x1-x4: no regression.

Rejected off-default knobs: `TF_DS_PASS_ROWS=2048`, `PREFETCH=0`, `PROMPT_ALIAS=0`, `TF_DS_IDX_SPLIT=0`,
bit-affecting routing knobs (`TF_DS_PROMPT_GEMM_ROWS=16/32/64`, `TF_DS_PROMPT_WINDOW_ROWS=64/96`, `TF_DS_PLAIN_ROWS=0/8`),
`TF_FILL_CHUNKS=0/2/4` (neutral), `TF_DS_ENGRAM_DEDUP=0` (noise; dedup kept on), and `TF_DS_PREFILL_SLICE=4`
(no measurable single-stream gain; kept off).
