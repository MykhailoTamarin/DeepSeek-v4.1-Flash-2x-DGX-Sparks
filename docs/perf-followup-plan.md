# Follow-up performance plan — profile gaps and host/overlap fixes

Historical plan/results for the closed profile/overlap experiment (base commit `1b143ea`, before the
consolidated patch). Its adopted diagnostics and Engram prompt AIO threshold are merged in the tree as
`zig/patches/0090-dsv41-profile-engram-aio.patch` (base commit `cf3cbaa`); the rejected pinned-row
experiment is not in the tree. Evidence is under `runs/perf-followup-2026-12-19/` on the Spark head.
Current production image at the time of this plan: `tensorfold-dsv41:exl3-tp2-79b541ef974c` (final
image from `0089`).

This plan targets the two large unexplained gaps found by the previous investigation:

1. **Decode per-round host time:** rank-1 profile measured `71.70 ms forward + 23.61 ms enqueue`
   per shared round on `code_t0_off` x4. `enqueue_ms` is the host time inside `round.forward` before
   the GPU forward; `follow_profile` already reports Engram read/hash but not decode/upload, and the
   remaining host time is not split.
2. **Long-context prefill Engram phase gap:** `prefill_phases_ms.engram` averaged 183 ms/chunk while
   the synced `prefill_engram_ms` stages summed to ~59 ms/chunk (2 calls/chunk). The difference is
   either read-ahead join/lead wait outside `engramApply` or unattributed host/sync work.

The rank-1 `RANK1_PROFILE=2` round phase timer also emitted `cuEventSynchronize:
CUDA_ERROR_INVALID_VALUE` / `follow_refused: CudaFailed` on graph rounds; `PhaseTimer` events were
recorded inside a stream capture.

## Merged in `0090-dsv41-profile-engram-aio.patch` (profile/diagnostics + Engram prompt AIO threshold)

The profile/diagnostics portion (no normal-path behavior):

- **Fix graph-round PhaseTimer error** in `round.zig` (`Graphs.run`): suppress `rd.timer` marks while
  capturing a stretch; restore it after capture. Eager rounds (`GRAPHS=0`) still record phase timings.
- **Prefill Engram wait/apply timers** in `model.zig` + `prompt.zig`:
  - `EngramHost.p_wait`: time around `rs.ahead` join and `m.lead.before` before `engramApply`.
  - `EngramHost.p_apply`: wall time of `prompt.engramApply` itself.
  - Only active when `eh.io != null` (profile mode); zero normal-path overhead.
- **Profile output** in `lanes_main.zig`:
  - `prefill_engram_ms` gains `"wait"` and `"apply"` (rank 1 follower and rank 0).
  - `follow_profile` gains `"engram_decode_ms"` and `"engram_upload_ms"` beside existing read/hash.
- No CUDA source changed; host compile/test should still pass 652/652.

## Phase 0 — build and verify patch 0090

On Spark head (detached jobs; keep existing image for rollback). The experiment branch was closed
after `0090-dsv41-profile-engram-aio.patch` was consolidated into the base commit `cf3cbaa`; use the
integration/feature branch under test instead of the deleted branch name:

```bash
cd /home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks
git fetch origin && git checkout <integration-or-feature-branch> && git pull --ff-only
export PATH="$HOME/.local/bin:$PATH"
# fresh apply check + host tests in a CPU-only container (use current running image as toolchain)
# (clone TensorFold at fbbc971, apply zig/patches/0001..0090, docker run --rm --network none ... /opt/zig/zig build test --summary all)
# build/start new image (old 79b... kept)
ENGRAM_WKV_FP8=1 PREPARE=1 ./start.sh restart   # detached via spark-job.sh, log under runs/perf-followup-2026-12-19/
```

Gate: patch series applies cleanly, host `zig build test` 23/23 steps / 652/652 tests, new image boots
on both Sparks, health OK, quantized Engram lines present, no `memguard`/`stall`/`pair-broken`.

## Phase 1 — profile decode host breakdown

1. Boot with `RANK1_PROFILE=2` (GRAPHS=1), run `code_t0_off` x4, 2 reps via sparkDash protocol with
   cooldown (fresh prompt salts not relevant for decode; no cache hits expected on short prompts):
   ```bash
   python3 -I tools/sparkdash_bench.py --suite decode --decode-cells code_t0_off \
     --concurrencies 4 --decode-reps 2 --out runs/perf-followup-2026-12-19/prof-decode.json \
     --markdown-out runs/perf-followup-2026-12-19/prof-decode.md
   ```
2. Stop rank 0 first, wait for rank 1 to exit, save rank-1 log, then `./stop.sh`.
3. Read `follow_profile`: `enqueue_ms`, `forward_ms`, `engram_hash_ms`, `engram_read_ms`,
   `engram_decode_ms`, `engram_upload_ms`. Verify no `cuEventSynchronize`/`follow_refused` errors.
4. Optional attribution-only run with `GRAPHS=0 RANK1_PROFILE=2` to get eager `phases_ms` for decode
   (profile syncs distort timing; use only for shares).

Interpretation / next change:
- If `engram_decode_ms` is large: `round.engramLand` decodes rows serially with `decodeRow` (the
  prompt path uses `decodeRows` threading only above 1M values); batch/parallelize the decode on
  host threads, or cache/pre-decode across stretches, and re-measure.
- If `engram_read_ms` is large: test `TF_DS_ENGRAM_LEAD=1`, `ENGRAM_AIO=1`, or moving reads/landing
  earlier/overlapping with graph replay; A/B only with the thermal gate.
- If the Engram timers are small but `enqueue_ms` remains large: isolate graph launch/capture/host
  loop (check graph cache hit logs / `GRAPHS=0` vs `1`, `TF_DS_GRAPH_CAP`); profile `round.forward`
  host sections directly.
- Do not treat profile-instrumented wall times as benchmark results.

## Phase 2 — profile long-context prefill Engram gap

1. On the same profile boot, run fresh-salt prefill 128K + 256K via sparkDash prefill suite:
   ```bash
   python3 -I tools/sparkdash_bench.py --suite prefill --prefill-sizes 128k,256k \
     --out runs/perf-followup-2026-12-19/prof-prefill.json \
     --markdown-out runs/perf-followup-2026-12-19/prof-prefill.md
   ```
2. Capture rank-1 profile output:
   - `prefill_engram_ms`: `calls`, `rows`, `upload`, `mm`, `exchange`, `gate`, `wait`, `apply`.
   - `prefill_phases_ms.engram` and all phases.
   - Compare `wait + apply` per call × calls/chunk against phase `engram` per chunk.
3. Interpretation / next change:
   - If `wait` is the missing time: read-ahead join/lead wait stalls GPU; investigate preserving
     read-ahead across chunks/pieces, moving the join after the previous GPU work is enqueued, or
     `TF_DS_ENGRAM_LEAD=1` / `ENGRAM_AIO=1` A/B. Measure cold prefill 64K/128K/256K A/B/A.
   - If `apply` exceeds the sum of synced stages: inspect host work inside `engramApply` (dedup plan,
     uploads, syncs) and split timers further.
   - If both match the phase, the phase timer is capturing unrelated GPU idle; use
     `TF_DS_CLOCK_MARKS`/eager profiling to locate it.

## Phase 3 — decode scheduling (only if host gaps are fixed or small)

- Fixed-draft rounds (`TF_DS_FIX_K=3`, concurrency 1/2/3/4 = R4/8/12/16) showed kernels are near
  saturated; multi-stream code t0 x4 is limited by row budget/draft allocation (max 16 rows/round,
  x4 depth capped at 3 drafts/stream).
- Evaluate draft-depth allocation/`TF_DS_ROUND_MS`/draft policy A/B on code/prose t0 with fixed-R
  and sparkDash medians; do not adopt without repeated gains and quality checks.
- Wider row kernels (>16) require kit/engine changes and are out of scope until host gaps are closed.

## Benchmark protocol (mandatory)

- Every timed prefill/decode benchmark step, cell, wave, warmup or repetition waits for **both**
  Sparks to reach <=60 °C (`sparkdash_bench.py` built-in gate or `spark-cool.sh`); record temps/waits.
- Use the sparkDash protocol/prompts (`tools/sparkdash_bench.py`), fresh UUID salts for cold prefill,
  discard/annotate cached rows, and keep requests unchanged. Correctness checks (`smoke.py`,
  `validate.py`, `toolcheck.py`, `needle.py`, streaming tool call) do not need cooldown.
- Run all builds/tests/benchmarks on Spark head, detached via `spark-job.sh`, never from the Pi.
  Do not modify `.env` permanently; use environment overrides per boot and restore.
- Preserve models, checkpoints, images, caches, old `runs/` evidence; save new evidence under
  `runs/perf-followup-2026-12-19/` on the Spark head.

## Acceptance gates for any adopted change

- `zig/patches/0001..009x` apply cleanly to fresh `fbbc971`; host `zig build test` 23/23 steps,
  652/652 tests.
- New image builds and boots on both Sparks; health OK; both ranks show Engram quantized lines; no
  `DISABLED`/memguard/stall/pair-broken/NCCL/OOM logs.
- `smoke.py`, `validate.py` 8/8, `toolcheck.py`, `needle.py`, `tool_choice: none`, live streamed tool
  call pass; fixed greedy prompt hashes unchanged (bit-exact for non-lossy changes).
- sparkDash-protocol A/B/A with <=60 °C cooldown shows repeatable improvement; record exact env/image/
  commit/config and temps/waits. Update README/CHANGELOG/docs and leave final image running; commit/push
  only the feature branch unless explicitly allowed to merge.

## Results — 2026-12-19/20 (Spark `spark-6b20` / `gx10-abdb`)

### Patch `0090` profile instrumentation

Image `tensorfold-dsv41:exl3-tp2-22f43ed4c685` (base `79b...` + `0090`); host tests
23/23 steps, 652/652 tests. Boot: health OK, both ranks 2× `engram wkv: quantized` lines, no
memguard/stall/pair-broken/DISABLED/NCCL/OOM. Profile boot `RANK1_PROFILE=2`:
0 occurrences of `cuEventSynchronize` / `follow_refused` (the graph `PhaseTimer` fix works).

Rank-1 `follow_profile` on `code_t0_off` x4 (2 reps, profile timings are attribution only):

| field | before pinned rows | after pinned rows (rejected experiment) |
| --- | --- | --- |
| rounds | 243 | 118 |
| `enqueue_ms` | 26.38 | 3.90 |
| `forward_ms` | 74.54 | 77.47 |
| `engram_read_ms` | 1.891 | 2.670 |
| `engram_hash_ms` | 0.004 | 0.005 |
| `engram_decode_ms` | 0.078 | 0.474 |
| `engram_upload_ms` | **23.721** | **0.059** |

Prefill rank-1 `prefill_engram_ms` (profile boot, 128K+256K, 310 calls / 155 chunks):
`wait` 156.99 ms/call, `apply` 275.86 ms/call, while the synced stages are `upload` 0.49,
`mm` 3.68, `exchange` 8.30, `gate` 5.16 ms/call (the pstamp syncs inside `engramApply`
inflate `apply`; `wait` is the read-ahead join). `prefill_phases_ms.engram` = 156.6 ms/chunk
(12.9% of the 1,216.5 ms/chunk phase total). The join wait is the next-chunk `engramReadAheadAll`
(two layers serial on the reader pool) not quite finishing before the next chunk's first Engram
layer; `ENGRAM_AIO`/`TF_DS_ENGRAM_LEAD` were swept in the closed prefill-knob experiment; results are in
`docs/prefill-knob-sweep-plan.md` and evidence under `runs/perf-followup-2026-12-19/`.

### Rejected experiment: pinned Engram decoded row buffers (branch-local patch, not in the tree)

The rejected branch-local patch allocated `EngramHost.rows`/`ahead_rows` in pinned
`cuda.HostBuffer` memory (with per-buffer events before reuse) so the streamed HtoD copies are
truly asynchronous. It removed the 23.7 ms host enqueue stall (enqueue 26.38 → 3.90 ms) but did
**not** move throughput: on image `65aec3801880` (3-rep sparkDash, ≤60 °C before every step,
fresh salts, `cached_tokens=0`):

| cell | base `79b...` README | `0090` + pinned-row experiment 3-rep |
| --- | --- | --- |
| prose t0 x1/x2/x3/x4 | 72.5 / 110.2 / 131.6 / 157.5 | 73.6 / 110.2 / 133.3 / 158.2 |
| code t0 x1/x2/x3/x4 | 118.3 / 151.5 / 166.7 / 162.0 | 118.3 / 151.4 / 167.3 / 163.4 |
| prefill 64K/128K/256K | 3,245.9 / 3,087.7 / 2,920.1 | 3,068.1 / 3,085.7 / 2,824.3 |

Correctness on `0090` + pinned-row experiment: smoke OK, validate 8/8, toolcheck OK, needle CORRECT (194,871 tok,
65.8 s), `tool_choice: none` (prompt tokens 5854 = auto, no tool_calls, repeat cached 4096),
live streamed tool call valid, fixed greedy hashes bit-identical to `79b...` (6/6). The host
stall was not on the GPU critical path (the round waits for the GPU anyway), so the pinned-row
patch is not adopted in the base tree; `0090-dsv41-profile-engram-aio.patch` (diagnostics + graph
timer fix + Engram prompt AIO threshold) is the merged change.
