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

## Results — 2026-12-20 (Spark head, branch image `b53b8e4c66db`)

Tested on branch `perf/ds41-decode-scaling` (`b4cde22` + `028272b` recipe-test fix), patch
`zig/patches/0091-dsv41-decode-scaling.patch` plus `ROUND_ROWS` 16..48 in `start.sh`/`scripts/config.sh`,
image `tensorfold-dsv41:exl3-tp2-b53b8e4c66db` (`tf.patches=b53b8e4c66db`, engine `fbbc971`, kit
`abe07c7d`). Fresh patch apply and host `zig build test --summary all`: 23/23 steps, 652/652 tests
passed. Recipe tests: `scripts/test_round_rows.py` initially failed because the branch widened
`ROUND_ROWS` to 16..48 without updating the test; fixed on the branch (`028272b`, accepts "", 16, 17,
32, 48 and rejects 0/15/49/garbage), then `test_round_rows.py` and `test_scripts.py` (35/35) passed;
`scripts/port_test.sh` is 148/153, identical on the base `cf3cbaa` tree (pre-existing golden drift,
not this branch). Boot healthy both ranks, quantized Engram lines, no bad log lines
(`decode-scaling/bootcheck.txt`), head MemAvailable 8.6 GiB / worker 9.4 GiB.

### Kit audit (read-only, actual kit on head)

`~/.cache/huggingface/tensorfold-dsv41/kit-abe07c7d/kit`, `kit_variants.py audit --rows 16/32/48
--engine-split` (`decode-scaling/kit-audit.txt`): every `_rowmm_parts` gate 17..32 / 17..48 is
covered by the engine's 16-row split (`split 16+16` / `16+16+16`, rc=1 because of 2 pre-existing
`MISSING _hc_mix_part rows 1/2 WORLD=2 XPF=1` entries that are also missing at baseline `--rows 16`);
no new missing launches are introduced by 32/48-row rounds. `ROUND_ROWS=32` and `48` booted and ran
decode without kernel-variant errors.

### Decode sweep (same image; sparkDash 3 reps per cell; fresh boots per env; <=60 C every warmup/rep)

Aggregate decode tok/s deltas vs default (prose/code t0 x1–x4; prose/code t0.7 thinking x1/x4):

| Arm | prose t0 x1/x2/x3/x4 | code t0 x1/x2/x3/x4 | prose t0.7 x1/x4 | code t0.7 x1/x4 |
| --- | --- | --- | --- | --- |
| base | 74.21 / 110.23 / 133.27 / 155.79 | 117.93 / 150.34 / 166.56 / 161.64 | 61.81 / 113.85 | 67.70 / 123.08 |
| `TURN_ALL=1` | −0.3 / −0.4 / −0.4 / **+1.2%** | −0.1 / +0.1 / −0.2 / +0.2% | +0.2 / +0.2% | −0.2 / −0.3% |
| `RROWS=16` | −0.1 / −0.1 / −0.3 / +1.4% | +0.3 / +0.3 / +0.2 / +1.5% | +0.3 / 0.0% | 0.0 / −0.2% |
| `RROWS=16 TURN_ALL=1` | −0.1 / −0.4 / −0.2 / +1.1% | 0.0 / +0.1 / −0.1 / +0.8% | +0.2 / −0.2% | +0.2 / −0.3% |
| `RROWS=32` | −0.4 / −0.1 / **+3.5%** / **−6.2%** | +0.1 / +0.4 / −1.3% / **+3.7%** | +0.1 / 0.0% | 0.0 / +0.3% |
| `RROWS=32 TURN_ALL=1` | **−3.3 / −1.8** / +2.3 / **−9.0%** | −0.1 / +0.1 / −1.4 / +4.2% | 0.0 / −0.2% | −0.4 / +0.5% |
| `RROWS=48` | −0.6 / 0.0 / +3.1 / **−6.1%** | +0.1 / +0.3 / −1.5 / **+4.1%** | −0.1 / 0.0% | −0.1 / +0.3% |
| `RROWS=48 TURN_ALL=1` | −0.2 / −0.2 / +3.5 / **−6.4%** | −0.2 / +0.3 / −1.8 / +4.1% | 0.0 / +0.1% | −0.3 / +0.4% |

`TURN_ALL=1` is flat (~±0.4%) except one prose x4 +1.2% sample; 16-row arms reproduce base within
noise. Wider rounds (`32`/`48`) raise code t0 x4 ~+4% (tokens/round 3.82 -> 4.88) but regress
prose t0 x4 by ~6-6.4% (tokens/round 2.56 -> 2.51) and code x3 by ~1.4%; with `TURN_ALL=1` they also
regress prose x1/x2 (~-3.3/-1.8%) and prose x4 to -9.0%. Per-cell wave samples are consistent (CV
<0.5%), so this is a real cell trade-off, not noise. No arm is non-inferior across x1/x2 and t0.7
thinking and none gives a repeatable gain wide enough to adopt.

### Fixed-R checks (`TF_DS_FIX_K=1..4`, `code_t0_off`, 2 reps, x1–x4; round_ms = decode_ms / rounds)

| K | x1 TTFT / round / tpr | x2 | x3 | x4 |
| --- | --- | --- | --- | --- |
| 1 | 197.9 ms / 32.97 ms / 2.306 | 287.2 / 43.60 / 2.180 | 404.9 / 55.93 / 2.165 | 499.1 / 66.46 / 2.128 |
| 2 | 195.3 / 37.07 / 3.244 | 286.3 / 51.70 / 3.105 | 404.4 / 66.40 / 3.077 | 500.6 / 79.85 / 3.034 |
| 3 | 193.6 / 40.22 / 3.912 | 287.0 / 57.88 / 3.874 | 394.3 / 75.31 / 3.861 | 502.9 / 89.37 / 3.712 |
| 4 | 194.6 / 42.79 / 4.483 | 286.3 / 63.17 / 4.483 | 393.8 / 82.37 / 4.500 | 507.8 / 86.89 / 3.737 |

TTFT, acceptance (0.805-0.906) and tokens/round scale with K as expected; the default scheduling
has no round-row bottleneck that a wider-round switch fixes without the prose x4 trade-off.

Default-image gates (`run_gates.sh`): smoke OK, validate 8/8, toolcheck OK, needle CORRECT
(194,871 tok, 63.7 s), `tool_choice: none` pass (5854 = auto, no tool_calls, repeat cached 4096), live
streamed tool call valid and server healthy; fixed greedy hashes p1–p3/p6 match baseline, p4
`add12d485f3f` is a known baseline nondeterministic outcome, p5 `67ae878bd5d4`.

**Verdict: rejected** — no repeatable gain from `TF_DS_DECODE_TURN_ALL` or wider `ROUND_ROWS`;
wider rounds regress prose x4 (and `TURN_ALL`+wider regress prose x1/x2). The integration branch does
not include the decode-scaling patch or the recipe `ROUND_ROWS` extension/test change; the branch keeps
them together with this results commit.
