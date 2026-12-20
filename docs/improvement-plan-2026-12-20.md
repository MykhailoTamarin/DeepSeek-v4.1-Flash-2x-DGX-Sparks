# Improvement plan — 2026-12-20 follow-up (items 1–5)

Base: `develop-1214` at `cf3cbaa695934e2e824d80554cbfe5e25d8b6ab3` (already includes `0001`–`0090`).
Live image: `tensorfold-dsv41:exl3-tp2-666200ce7376` (engine pin `fbbc971`, kit `abe07c7d`).
Do **not** modify `develop-1214` directly while experimenting; create one independent feature branch per
workstream from `cf3cbaa`. Preserve old images, checkpoints, models, Engram shards, caches, and all `runs/`
evidence. Final consolidation goes on a new integration branch; merge only if explicitly authorized.

## Current baseline and known evidence

- Host tests on `666200ce7376`: 23/23 steps, 652/652 tests.
- Correctness: smoke OK, validate 8/8, toolcheck OK, needle 194,871 tok CORRECT, `tool_choice: none`,
  live streamed tool call, fixed greedy hashes 6/6 match `79b...` (one short prompt is nondeterministic
  even on the base image).
- Final sparkDash (image `666200ce7376`, ≤60 °C gate before every timed step, fresh UUID prefill salts,
  `cached_tokens=0`):
  - Prefill 4K/8K/16K/32K/64K/128K/256K tok/s: **3,256.2 / 3,177.1 / 3,262.4 / 3,319.3 / 3,243.0 /
    3,135.8 / 2,993.9** (TTFT 1.46/2.78/5.22/10.07/20.41/42.00/87.76 s).
  - Decode aggregate tok/s x1/x2/x3/x4:
    - prose t0: 73.7 / 109.8 / 132.3 / 157.0
    - prose t0.7 thinking: 61.5 / 84.2 / 100.1 / 113.2
    - code t0: 117.4 / 149.6 / 166.0 / 162.4
    - code t0.7 thinking: 67.1 / 95.0 / 110.5 / 122.2
- Profile attribution (profile-instrumented timings are for attribution only, never speed claims; evidence
  under `runs/perf-followup-2026-12-19/prof-*`, `prof2-*`):
  - Prefill phase shares: `moe` 396.0 ms/chunk (31.3%), `attn` 376.3 (29.9%), `engram` 156.6 (12.9%),
    `mix_attn` 73.2, `mix_ffn` 76.0, `gather_a` 68.9, `gather_m` 68.6; ~1,216.5 ms/chunk.
  - Prefill Engram (310 calls = 2 layers × 155 chunks): `wait` ~157 ms/call (read-ahead join), `exchange`
    8.30 ms/call, `gate` 5.16, `mm` 3.68, `upload` 0.49; `apply` is inflated by profile syncs.
  - Decode: rank-1 `forward_ms` ~74.5, `enqueue_ms` 26.4 (pinned row experiment cut enqueue to 3.9 ms
    with no throughput change); `engram_read_ms` ~1.9, `decode` ~0.1, `upload` 23.7 (0.06 pinned).
  - Fixed-R decode (`TF_DS_FIX_K`): R4/R8/R12/R16 round times ≈42.6/60.7/79.5/94.0 ms; round row cap 16;
    tokens/stream-round drops from ~5.3 at x1 to ~3.8 at x4 (code t0); prose acceptance ~0.62–0.72,
    code ~0.85–0.94.
- Already rejected (do not re-try blindly): pinned Engram decoded rows, draft scheduling env knobs
  (`ROUND_MS`, `DRAFT_SLACK`, `MOST_DRAFTS`, `COPY_RATE`, `T25_DRAFT_CAL`, `DRAFTS=0`), exact-R Engram
  decode kernels, small-M QMMA/L2/wide-tile Engram decode variants, prefill runtime knobs
  (`PASS_ROWS`, `PASS_FROM`, `FILL_CHUNKS`, prompt GEMM/window/plain rows, `PREFETCH`, `PROMPT_ALIAS`,
  `IDX_SPLIT`, `ENGRAM_DEDUP`, prefill slices). Details in `docs/perf-investigations.md`,
  `docs/perf-followup-plan.md`, `docs/prefill-knob-sweep-plan.md`.

## Workstream 1 — Engram prefill overlap / host wait

Goal: reduce the ~157 ms/call read-ahead join wait and overlap Engram read/decode/upload/exchange/gate
with GPU layers; target a repeatable cold-prefill gain at 64K–256K (especially 128K/256K) with no
4K–64K regression.

Investigate:
1. Confirm with a profile boot on `666200ce7376` (or the next experiment image) where the wait is:
   first-chunk vs next-chunk prefetch, layer 1 vs layer 14 join, pool vs AIO/LEAD path, piece mode
   (`TF_FILL_CHUNKS=1`), and whether `TF_DS_ENGRAM_AIO_FROM` boundary is exercised.
2. Preserve/overlap prompt read-ahead across chunks and pieces:
   - double-buffer `ahead_rows`/`ahead_w`/`ahead_s` so the next chunk's prefetch starts earlier (e.g.
     at chunk open when the current chunk's rows are already ready, or while layer 1 runs);
   - allow the two Engram layers' reads to overlap (pool currently has a single active job; AIO rings
     are separate) or make the reader pool support two concurrent gather jobs;
   - keep events/lifetime correct when pinned/async uploads are used.
3. Overlap exchange/gate with other work where data dependencies allow; avoid extra syncs on the
   critical path.
4. Re-profile with `RANK1_PROFILE=2`, confirm no `cuEventSynchronize`/`follow_refused` errors, and
   stop rank 0 first to capture rank-1 profile output.

Acceptance:
- Fresh patch series applies; host `zig build test --summary all` 23/23 steps, 652/652 tests.
- Both ranks boot health OK, quantized Engram lines, no memguard/stall/pair-broken/DISABLED/NCCL/OOM.
- sparkDash prefill A/B/A (64K/128K/256K, ≥3 reps, fresh salts, `cached_tokens=0`, ≤60 °C before every
  step) shows repeatable gain; no decode regression; fixed greedy hashes unchanged.
- Update README/CHANGELOG/docs and patch README if adopted; otherwise document negative result.

## Workstream 2 — MoE / attention prefill kernels

Goal: attack the largest prefill phases (`moe` ~31%, `attn` ~30%) beyond runtime knobs.

Investigate:
1. Re-profile eager prefill phases on `666200ce7376` (and after Workstream 1 if combined) to get current
   shares; split MoE gate/up/down, expert routing/gathers, attention core/woa/indexer.
2. Engine/kit levers (patch-only, no hand edits in the image):
   - prefill MoE FP8 tile/work-order/threshold tuning; grouped GEMM shape/row padding; expert gather
     overhead; shared expert launch;
   - attention prefill kernel/tile/split-K or indexer selection thresholds; QMMA prefill tile/threshold;
   - check whether changes are bit-exact; if lossy, run prose/coding quality evaluation and document.
3. Use fixed-shape comparisons where possible and keep changes scoped to a feature branch.

Acceptance:
- Same gates as Workstream 1, plus quality/eval evidence for any lossy change; sparkDash prefill A/B/A
  showing repeatable gain at 4K–256K (or at least no regression + clear targeted gain), decode flat.

## Workstream 3 — Decode multi-stream scaling / wider row kernels

Goal: improve x3/x4 multi-stream decode (currently limited by the 16-row round cap and draft allocation)
without hurting x1/x2 or t0.7 thinking cells.

Investigate:
1. Confirm the row-budget bottleneck with fixed-R and natural cells; record round time, acceptance,
   tokens/round, TTFT for prose/code t0 and t0.7 thinking x1–x4.
2. Engine/kit work (requires changes beyond env knobs):
   - wider row kernels / `ROUND_ROWS` >16 (kit/engine patch; verify kit kernel variants exist);
   - draft-depth/row allocation improvements beyond the tested env knobs (e.g. per-stream cost model,
     adaptive depth, copy-window policy) with 5-rep A/B/A if a candidate emerges;
   - kernel-level decode optimizations (Engram decode/upload overlap, attention/MoE decode kernels).
3. Do not adopt lossy or scheduling changes that only help one cell while regressing another; test
   t0.7 thinking cells as well.

Acceptance:
- Fresh patch series + host tests 23/23, 652/652.
- sparkDash decode prose/code t0 x1–x4 and prose/code t0.7 thinking x1/x4, ≥3 reps sweep + 5-rep A/B/A
  for winners; fixed greedy hashes/smoke/validate/toolcheck/needle/tool_choice/streamed tool call.
- If wider row kernels require kit changes, document exact kit pin/rebuild and keep rollback image.

## Workstream 4 — Short-prompt prefill consistency (4K–64K)

Goal: understand the small run-to-run dip at 8K/16K (final 3,177/3,262 vs earlier 3,243/3,316) and
determine whether there is a real short-prompt optimization or just session noise.

Investigate:
1. Repeat sparkDash prefill 4K/8K/16K/32K/64K across multiple fresh boots with strict cooldown and
   fresh salts; compute median/variance and compare `79b...`/`666200ce7376` baselines.
2. If a consistent gap exists, profile short-prompt chunks and inspect prompt GEMM/window routing,
   plain-row padding, piece/slice boundaries, and first-chunk effects. Runtime knobs already tested were
   neutral/bit-affecting; only promote a change with repeatable gain and fixed hashes (or documented
   lossy evaluation).
3. If it is noise, record the evidence and close the item as no-change.

Acceptance:
- Repeatable measurement table with temps/waits and `cached_tokens=0`; no speculative changes from a
  single noisy run. If a change is adopted, full gates + README/CHANGELOG updates.

## Workstream 5 — Determinism / diagnostics / docs cleanup

Goal: understand the intermittent greedy hash nondeterminism and clean up stale experiment docs.

Investigate:
1. Reproduce the short-prompt nondeterminism (`p4` 200-word prompt, occasionally `p5` 900-word prompt)
   on `666200ce7376` and on `79b...`; run the same prompt repeatedly, across boots, with/without drafts,
   FP8 MoE/dense toggles (`TF_DS_MOE_PREFILL_FP8=0`, `TF_DS_LINEAR_FP8=0`, `ENGRAM_WKV_FP8=0`), and
   concurrency to isolate whether it is FP8 kernel reduction/batch order, prompt cache state, or draft
   path. Use `tools/exact.py`/`gates.py`-style fixed greedy prompt hashes; record `token_sha` and text.
2. If a deterministic fix is practical, implement it in a patch and verify bit-identical fixed outputs
   across repeated runs/boots without throughput regression; otherwise document the exact repro and
   known non-determinism with evidence.
3. Docs cleanup: `docs/perf-followup-plan.md` and `docs/prefill-knob-sweep-plan.md` still refer to
   deleted experiment branches/branch-local patch numbers; update wording to point to merged `0090` and
   the evidence under `runs/`, and ensure `zig/patches/README.md`/CHANGELOG/README/measurements stay
   consistent.

Acceptance:
- Repro/root-cause note with evidence; fix if adopted passes all gates and hash checks; docs/links
  consistent with the current branch/image state.

## Cross-cutting process (mandatory)

- Load the `spark-testing` skill first and obey its hard rules.
- Head `administrator@192.168.88.56`, worker `administrator@192.168.88.57` (worker read-only checks).
- Head checkout `/home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks`; API `http://127.0.0.1:8888`,
  key `~/.local/state/dsv41-tensorfold/api-key` (never print secrets).
- One independent feature branch per workstream from `develop-1214` at `cf3cbaa`; never stack/merge
  experiment branches. Build/test/restart/benchmarks detached on head via `spark-job.sh`; logs/PID/rc
  under `runs/improvement-2026-12-20/`.
- Thermal cooldown: both Sparks ≤60 °C before every timed warmup/calibration/size/cell/wave/repetition;
  `tools/sparkdash_bench.py` built-in gate or `spark-cool.sh`; record temps/waits; fresh UUID salts;
  `cached_tokens=0`; profile timings never speed claims.
- Patch procedure: edit only `zig/patches/*.patch`; regenerate cleanly from fresh `fbbc971` clone with
  earlier patches in filename order; verify whole series applies; host tests 23/23 / 652/652.
- Never commit `.env`; use per-boot env overrides (head `.env` currently synced to final defaults:
  `ENGRAM_AIO=1`, `TF_DS_ENGRAM_LEAD=1`, `TF_DS_ENGRAM_AIO_FROM=70000`). Preserve old images/evidence;
  no deletions without approval.
- Final: consolidate only repeatable adopted improvements into one clean integration branch from
  `develop-1214` at `cf3cbaa` (resolve/renumber patches cleanly; avoid multiple small patches touching
  the same files), run full gates + full sparkDash run with cooldown, update README/CHANGELOG/docs,
  commit/push feature/integration branch, leave final image running, write report with adopted/rejected
  evidence and leftovers. Do not merge to `develop-1214` without explicit authorization.
