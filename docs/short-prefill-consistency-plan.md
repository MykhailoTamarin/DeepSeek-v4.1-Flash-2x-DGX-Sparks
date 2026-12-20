# Short-prompt prefill consistency (4K–64K) — branch plan and Spark test protocol

Branch: `perf/ds41-short-prefill` (independent from base commit `cf3cbaa`, patches
`0001`–`0090`; `develop-1214` is not used or modified by this branch).
Code: `tools/prefill_consistency.py` (measurement driver + analysis; no engine patch).

## Goal

Understand the small run-to-run dip at 8K/16K in the final sparkDash prefill table
(8K 3,177.1 / 16K 3,262.4 tok/s vs earlier 3,243 / 3,316) and decide whether there is a
real short-prompt optimization or just session/boot noise. Runtime knobs already swept
(`TF_DS_PASS_ROWS`, `TF_DS_PASS_FROM`, `TF_FILL_CHUNKS`, prompt GEMM/window/plain rows,
`PREFETCH`, `PROMPT_ALIAS`, `TF_DS_IDX_SPLIT`, `TF_DS_ENGRAM_DEDUP`, prefill slices) were
neutral or bit-affecting; do not re-promote them from a single noisy run.

## What this branch provides

`tools/prefill_consistency.py`:

- `run --runs N --prefill-sizes 4k,8k,16k,32k,64k --out-dir ...` runs the sparkDash prefill
  protocol N times against the live server (fresh UUID salts each sample, built-in
  both-Sparks <= 60 °C cooldown before every warmup/calibration/size/rep), then writes a
  JSON and Markdown summary.
- `analyze FILE... --out ... --markdown-out ...` summarizes one or more recorded sparkDash
  JSON files (e.g. one per fresh boot): per size, uncached sample count, median/mean/stdev/
  min/max/CV of prefill tok/s, TTFT median, cached-row and error counts. Cached rows
  (`cached_tokens > 0`) are excluded from tok/s stats and flagged.

No engine/kernel/recipe behavior changes are made by this branch; it only prepares the
measurement tooling and protocol so the Spark test session can collect repeatable evidence.

## Spark test protocol (run on head; not run during preparation)

All commands on the Spark head, detached via `spark-job.sh`, evidence under
`runs/improvement-2026-12-20/short-prefill/`. Preserve old images and `.env`; use per-boot
env overrides and restore defaults. One branch per boot sequence.

1. Record baseline image/commit/config (`tensorfold-dsv41:exl3-tp2-666200ce7376`, engine pin
   `fbbc971`, kit `abe07c7d`) and the Spark temps.
2. Repeat sparkDash prefill 4K/8K/16K/32K/64K across multiple fresh boots (at least 3 boots
   per image; compare `666200ce7376` and, if needed, `79b541ef974c`) with strict cooldown
   and fresh UUID salts:
   ```sh
   cd /home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks
   python3 -I tools/prefill_consistency.py run --runs 3 \
     --prefill-sizes 4k,8k,16k,32k,64k \
     --out-dir runs/improvement-2026-12-20/short-prefill/boot1
   ```
   For fresh-boot arms, restart between boots and run once per boot; then combine all JSONs:
   ```sh
   python3 -I tools/prefill_consistency.py analyze \
     runs/improvement-2026-12-20/short-prefill/boot1/prefill-run*.json \
     runs/improvement-2026-12-20/short-prefill/boot2/prefill-run*.json \
     runs/improvement-2026-12-20/short-prefill/boot3/prefill-run*.json \
     --out runs/improvement-2026-12-20/short-prefill/consistency.json \
     --markdown-out runs/improvement-2026-12-20/short-prefill/consistency.md
   ```
   Every timed step must have both Sparks <= 60 °C (`sparkdash_bench.py` built-in gate; use
   `spark-cool.sh` before any custom prefill command). Require `cached_tokens=0` on every
   measured row; discard/annotate cached rows. Record temps/waits (the JSON has
   `cooldown_waits` and per-sample `cooldown`).
3. If a consistent gap exists (median difference beyond the observed CV), profile short
   prompt chunks with `RANK1_PROFILE=2` (4K/8K/16K, stop rank 0 first to capture rank-1
   profile, save both logs, then `./stop.sh`) and inspect prompt GEMM/window routing,
   plain-row padding, piece/slice boundaries, first-chunk effects. Only promote a change
   with repeatable gain, full gates, and fixed greedy hashes (or documented lossy quality
   evaluation).
4. If the gap is within noise, record the evidence and close the item as no-change; do not
   make speculative changes from a single noisy run.
5. Correctness gates for any adopted change: host tests (fresh clone + patches, 23/23 steps,
   652/652 tests), `smoke.py`, `validate.py` 8/8, `toolcheck.py`, `needle.py`,
   `tool_choice: none`, live streamed tool call, fixed greedy hashes.

## Acceptance

- Repeatable measurement table with temps/waits and `cached_tokens=0`; median/variance
  comparison across fresh boots and images.
- No speculative changes from a single noisy run. If a change is adopted: full gates +
  README/CHANGELOG/docs updates; if noise: evidence recorded and item closed as no-change.

## Rollback

No serving changes; keep the base image `tensorfold-dsv41:exl3-tp2-666200ce7376`. Do not
delete old images, models, Engram shards, checkpoints, caches, or `runs/` evidence.

## Results — 2026-12-20 (Spark head, base image `666200ce7376`)

Ran `tools/prefill_consistency.py` on `tensorfold-dsv41:exl3-tp2-666200ce7376` (`tf.patches=666200ce7376`,
engine `fbbc971`, kit `abe07c7d`, default `.env`) on three fresh boots, one `run --runs 1` per boot,
sizes 4K/8K/16K/32K/64K, sparkDash protocol with fresh UUID salts, `cached_tokens=0` on every row and
the built-in both-Sparks <= 60 C cooldown before every warmup/calibration/size/rep (waits/temps in each
sample's `cooldown` field). Evidence: `runs/improvement-2026-12-20/short-prefill/boot{1,2,3}/` and
`consistency.{json,md}`.

| Size | n (uncached) | median tok/s | mean | stdev | CV % | min / max | TTFT median (s) | cached/errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4K | 9 | 3234.1 | 3240.4 | 22.5 | 0.70 | 3224.8 / 3297.9 | 1.45 | 0 cached / 0 errors |
| 8K | 9 | 3242.4 | 3233.5 | 35.7 | 1.10 | 3151.5 / 3264.6 | 2.71 | 0 cached / 0 errors |
| 16K | 9 | 3275.6 | 3269.0 | 50.4 | 1.54 | 3177.6 / 3319.0 | 5.19 | 0 cached / 0 errors |
| 32K | 9 | 3306.9 | 3284.3 | 58.0 | 1.75 | 3157.3 / 3339.5 | 10.09 | 0 cached / 0 errors |
| 64K | 6 | 3270.9 | 3256.7 | 53.3 | 1.63 | 3159.0 / 3308.9 | 20.22 | 0 cached / 0 errors |

Per-boot medians (tok/s):

| Boot | 4K | 8K | 16K | 32K | 64K |
| --- | ---: | ---: | ---: | ---: | ---: |
| boot1 | 3231.3 | 3213.4 | 3236.6 | 3238.7 | 3199.5 |
| boot2 | 3237.1 | 3258.3 | 3313.2 | 3332.9 | 3299.7 |
| boot3 | 3231.1 | 3242.4 | 3308.7 | 3313.4 | 3270.9 |

The 8K/16K dip seen in boot1/boot3 against boot2 (up to 2.3% between boot medians at 16K) is within the
observed boot/session variance (within-boot CV 0.13-2.36%, across-boot median spread up to 2.3%), and
the combined 8K/16K medians are within 1.5% of the prior README session's 3,177/3,262 tok/s. There is
no consistent short-prompt gap to profile or fix; the branch makes no serving change and is closed as
no-change (the measurement harness is the only tooling contribution). No old images, models, Engram
shards, checkpoints, caches, or `runs/` evidence were touched.
