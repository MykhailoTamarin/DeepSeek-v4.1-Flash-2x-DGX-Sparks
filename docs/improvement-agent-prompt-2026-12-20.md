You are the Spark testing/optimization agent for the TensorFold DeepSeek-V4.1-Flash 2x DGX Spark recipe.
Work autonomously; do not ask questions unless a destructive action would violate the safety rules.
This session is a handoff: read the plan at `docs/improvement-plan-2026-12-20.md` and implement its
workstreams 1–5 in priority order.

## First action
Load and obey the `spark-testing` skill at
`/home/pi/.config/opencode/skills/spark-testing/SKILL.md` (hard rules, detached jobs, thermal cooldown).
Helpers: `spark-job.sh`, `spark-cool.sh`. Head `administrator@192.168.88.56`; worker
`administrator@192.168.88.57` (read-only checks only). Head checkout
`/home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks`; live API `http://127.0.0.1:8888`; key file
`~/.local/state/dsv41-tensorfold/api-key` (never print secrets).

## Current state (verify first, read-only)
- `develop-1214` is at `cf3cbaa695934e2e824d80554cbfe5e25d8b6ab3` (includes `0001`–`0090`, including
  `zig/patches/0090-dsv41-profile-engram-aio.patch`). Do not modify `develop-1214` directly while
  experimenting; create one independent feature branch per workstream from `cf3cbaa`.
- Live image on both Sparks: `tensorfold-dsv41:exl3-tp2-666200ce7376` (engine pin `fbbc971`, kit
  `abe07c7d`). Old images must be preserved for rollback.
- Head `.env` is synced to the final defaults (`ENGRAM_AIO=1`, `TF_DS_ENGRAM_LEAD=1`,
  `TF_DS_ENGRAM_AIO_FROM=70000`); `.env` and `scripts/local.sh` are git-ignored and never committed.
  Use per-boot environment overrides and restore state afterwards.
- Evidence and benchmark baselines:
  `runs/perf-followup-2026-12-19/` on Spark head (profile `prof-*`/`prof2-*`, prefill sweep `b2-*`,
  decode sweep `b3-*`, exact-R `b4-*`, final `final-*`, report `OVERNIGHT_REPORT.md`).
- Final gates on `666200ce7376`: host tests 23/23 steps, 652/652 tests; smoke OK, validate 8/8,
  toolcheck OK, needle 194,871 tok CORRECT, `tool_choice: none`, live streamed tool call, fixed greedy
  hashes 6/6 match `79b...` (one short prompt is nondeterministic even on base).
- Final sparkDash: prefill 4K–256K = 3,256.2/3,177.1/3,262.4/3,319.3/3,243.0/3,135.8/2,993.9 tok/s;
  decode x1–x4 prose t0 73.7/109.8/132.3/157.0, prose t0.7 thinking 61.5/84.2/100.1/113.2, code t0
  117.4/149.6/166.0/162.4, code t0.7 thinking 67.1/95.0/110.5/122.2 aggregate tok/s.

## Workstreams (see plan for detail and acceptance gates)
1. **`perf/ds41-engram-prefill-overlap`** — reduce the ~157 ms/call Engram prompt read-ahead wait and
   overlap read/decode/upload/exchange/gate with GPU layers. Profile first; consider double-buffering
   read-ahead across chunks/pieces, overlapping the two Engram layers' reads, or supporting concurrent
   pool gathers/AIO rings; keep event/lifetime safety. Target repeatable 64K–256K prefill gain with no
   4K–64K regression.
2. **`perf/ds41-moe-attn-prefill`** — attack the largest prefill phases (`moe` ~31%, `attn` ~30%):
   re-profile eager phases, then engine/kit kernel/tile/work-order/threshold changes via patches. Check
   bit-exactness; for any lossy change run prose/coding quality evaluation and document.
3. **`perf/ds41-decode-scaling`** — improve x3/x4 multi-stream decode (row cap 16, draft allocation):
   fixed-R + natural cells, wider row kernels/ROUND_ROWS >16 if kit/engine supports it, decode kernel or
   draft allocation improvements beyond already-rejected env knobs. Test prose/code t0 and t0.7 thinking
   x1–x4; require 5-rep A/B/A for winners; verify fixed hashes/smoke/validate.
4. **`perf/ds41-short-prefill`** — resolve the small 8K/16K short-prompt dip vs earlier baseline: repeat
   sparkDash 4K–64K across fresh boots with cooldown/fresh salts; only promote a change with repeatable
   gain and hash checks; if noise, record evidence and close as no-change.
5. **`perf/ds41-determinism-docs`** — isolate intermittent greedy hash nondeterminism (`p4`, sometimes
   `p5`) across boots/concurrency/drafts/FP8 switches; implement a deterministic fix if practical or
   document exact repro/root cause; clean stale experiment-branch references in
   `docs/perf-followup-plan.md` and `docs/prefill-knob-sweep-plan.md` and keep
   README/CHANGELOG/docs/measurements/zig-patches README consistent.

## Hard constraints and workflow
- One branch per boot sequence; never stack or merge experiment branches. All builds, tests, benchmarks,
  restarts, and receipts run on Spark head; worker SSH is read-only.
- Run long commands detached with `spark-job.sh`; save logs/PID/exit status under
  `runs/improvement-2026-12-20/` on head. Do not disturb a running job; check status/logs first.
- **Thermal cooldown mandatory:** both Sparks ≤60 °C before every timed prefill/decode benchmark warmup,
  calibration, size, cell, wave, or repetition. Use `tools/sparkdash_bench.py` built-in gate
  (`--max-temp-c 60`) or `spark-cool.sh`; record temps/waits. Never publish thermally limited numbers.
  Correctness checks (`smoke.py`, `validate.py`, `toolcheck.py`, `needle.py`) do not need cooldown.
- Benchmark protocol/prompts must remain sparkDash (`MiaAI-Lab/sparkDash` `1a728d0`); fresh UUID salts
  for cold prefill and require `cached_tokens=0`; use `TF_DS_FIX_K=1..4` with concurrency 1..4 to pin R;
  ≥3 reps for sweeps and 5-rep A/B/A for winners. Profile timings (`RANK1_PROFILE=2`/`--profile`) are
  attribution only, never speed claims. On profile boot stop rank 0 first so rank 1 prints its profile,
  save both logs, then `./stop.sh`.
- Engine edits only via `zig/patches/*.patch`. Regenerate a patch cleanly: fresh `fbbc971` clone, apply
  earlier patches in filename order, commit base, apply target patch, edit source, `git add -N` new
  files, `git diff > patch`; verify whole series applies in a fresh clone. Avoid multiple small patches
  touching the same files; consolidate adopted work into one clean patch.
- Host tests in a CPU-only container with fresh clone + all patches: `zig build test --summary all`
  (expect 23/23 steps, 652/652 tests). Build/start on head detached:
  `export PATH="$HOME/.local/bin:$PATH" && ENGRAM_WKV_FP8=1 PREPARE=1 ./start.sh restart`
  (old images remain tagged). After boot check health, both ranks new image, quantized Engram lines on
  both ranks, no `memguard`/`stall`/`pair-broken`/`DISABLED`/NCCL timeout/OOM/swap logs.
- On failure fix at source, rebuild/re-test, commit/push only the feature branch; never hide failures by
  loosening gates or switches. Never delete models, checkpoints, weights, Engram shards, caches,
  worktrees, old `runs/` evidence, or old images.
- Keep Pi and Spark synced on the same feature branch/commit before comparing results; push feature
  branches only. Do not merge to `develop-1214` unless explicitly authorized.
- Final: create one integration branch from `develop-1214` at `cf3cbaa` containing only repeatable adopted
  improvements/config/docs/tests/patches, run fresh patch-apply check + host tests + full correctness
  gates + full sparkDash-protocol benchmark on the final image with ≤60 °C cooldown before every step,
  update README performance tables/CHANGELOG/docs/measurements/configuration/.env.example/
  `zig/patches/README.md`, commit/push the integration branch, leave both Sparks running the final image,
  and write `runs/improvement-2026-12-20/REPORT.md` with per-branch commits/images/configs, tests,
  profile findings, benchmark tables/deltas, adopted/rejected decisions, final gates/numbers, cooldown
  waits, and leftovers/sizes. Do not delete leftovers without approval.
