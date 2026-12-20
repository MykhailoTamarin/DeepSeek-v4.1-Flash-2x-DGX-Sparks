# Changelog

## 2026-12-20 — follow-up integration (`perf/ds41-adopted-2026-12-20`; patch `0091`)

Integration branch from base `cf3cbaa` (`develop-1214` untouched): `0001`–`0090` unchanged, one new engine patch,
plus the docs cleanup and measurement tools.

- **Adopted `zig/patches/0091-dsv41-moe-fp8-slab48.patch`** (always on): raises the MoE FP8 prefill `x_rot` slab
  from 32 to 48 items (`kSlabItemsFp8` in `moe_prefill_fp8.cuh` and `moe_prefill_fp8.zig`; 30 MiB scratch,
  48×9 = 4.5 waves of 96 CTAs). Bit-exact scheduling only — no arithmetic, routing, kernel or output change.
  Spark sweep: slab48 LIFO order +1.3/+0.6/+1.0/+1.1% at 8K/32K/64K/128K vs default slab 32 (n=6/6/4/4); A/B/A vs
  default +0.06/+0.58/+0.03/+0.34/+0.29/+0.55/+0.46% at 4K–256K; decode prose/code t0 x1–x4 flat; slab16 −1%,
  FIFO order and the QMMA tile/threshold and `IDX_SPLIT_MIN` knobs neutral or worse and not adopted.
- **Docs cleanup / determinism / tools**: stale experiment-doc references point to merged `0090` and `runs/` evidence;
  `docs/determinism-investigation.md` records the fixed-greedy nondeterminism root cause (non-associative fp32
  `atomic_add4` expert accumulation in FP8 MoE `dn_kernel_fp8`; deterministic reference `TF_DS_MOE_PREFILL_FP8=0`);
  added `tools/determinism_probe.py` and `tools/prefill_consistency.py`.
- **Final image `tensorfold-dsv41:exl3-tp2-e1b7c4ab28b5`** (`tf.patches=e1b7c4ab28b5`, engine `fbbc971`, kit
  `abe07c7d`): fresh series `0001`–`0091` applies cleanly on `fbbc971`; host `zig build test --summary all`
  **23/23 steps succeeded, 652/652 tests passed**. Both ranks booted healthy (quantized Engram lines, no
  memguard/stall/pair-broken/DISABLED/NCCL timeout/OOM/swap); MemAvailable 8.3/9.2 GiB; disk 2.3T free.
- **Gates**: smoke OK; validate 8/8; toolcheck OK; needle CORRECT (194,871 tok, 66.7 s); `tool_choice: none`
  (prompt tokens 5854 = auto, no tool_calls, repeat cached 4096); live streamed tool call valid + healthy; fixed
  greedy hashes match baseline within the known p4/p5 nondeterminism.
- **Final sparkDash** (both Sparks ≤60 C before every warmup/calibration/size/cell/wave/rep, fresh UUID salts,
  `cached_tokens=0`): prefill 4K/8K/16K/32K/64K/128K/256K = **3,280.9 / 3,278.9 / 3,348.9 / 3,357.6 / 3,288.0 /
  3,159.1 / 3,056.1 tok/s** (TTFT 1.43/2.68/5.08/9.94/20.12/41.68/85.96 s; +0.7/+3.2/+2.7/+1.2/+1.4/+0.7/+2.1% vs the
  previous table); decode x1–x4 aggregate tok/s prose t0 **74.2/110.0/133.3/157.2**, prose t0.7 thinking
  **61.9/84.7/100.7/114.0**, code t0 **118.2/151.2/167.0/162.1**, code t0.7 thinking **67.7/95.7/111.1/123.2**.
- Other experiment branches (Engram overlap, decode scaling, short-prefill consistency) were not adopted; evidence
  and `REPORT.md` are under `runs/improvement-2026-12-20/` on the Spark head.

## 2026-12-20 — overnight performance integration (base `cf3cbaa`; consolidated patch `0090`)

Integrated base `cf3cbaa`, containing only the repeatable adopted changes from the four independent experiment
branches (which are now closed; evidence under `runs/perf-followup-2026-12-19/` on the Spark head). Host tests
**23/23 steps, 652/652 tests**; patch series `0001`-`0090` applies cleanly to a fresh `fbbc971` checkout. Final image
`tensorfold-dsv41:exl3-tp2-666200ce7376` runs on both Sparks; old images retained for rollback.

- **Adopted `zig/patches/0090-dsv41-profile-engram-aio.patch`** (one consolidated patch from the closed
  profile/overlap and prefill-knob experiments, touching `lanes_main.zig`, `model.zig`, `prompt.zig`, `round.zig`):
  - Profile/diagnostics only: `PhaseTimer` marks are suppressed during CUDA graph capture, removing the rank-1
    `cuEventSynchronize: CUDA_ERROR_INVALID_VALUE` / `follow_refused` errors; profile output adds
    `prefill_engram_ms.wait/apply` and follower `engram_decode_ms`/`engram_upload_ms`. No normal-path behavior.
  - Engram prompt reads: prompts >= `TF_DS_ENGRAM_AIO_FROM` tokens (default 70,000) read each Engram layer's prompt
    rows on the AIO ring and with `TF_DS_ENGRAM_LEAD=1` a chunk ahead; shorter prompts keep the reader pool. Recipe
    defaults `ENGRAM_AIO=1`, `TF_DS_ENGRAM_LEAD=1`, `TF_DS_ENGRAM_AIO_FROM=70000` in `scripts/config.sh` and
    `.env.example`. Rationale (sparkDash prefill sweep, cooldown, fresh salts): `ENGRAM_AIO=1 + LEAD=1` gave 128K
    +2.1% / 256K +3.7% in A/B/A but unconditional AIO/LEAD cost 4-11% at 4K-32K; the threshold keeps 4K-64K at
    baseline while 128K/256K gain (+0.3/+0.4/+1.0/+2.4% in the branch screen; final full run 128K 3,135.8, 256K
    2,993.9 tok/s, TTFT 42.00/87.76 s).
- **Final gates** (`runs/perf-followup-2026-12-19/` on Spark head): boot OK on both ranks, 2× `engram wkv: quantized`,
  `engram-lead: on`, no memguard/stall/pair-broken/DISABLED/NCCL/OOM. `smoke.py` OK, `validate.py` 8/8,
  `toolcheck.py` OK, `needle.py` CORRECT (194,871 tok, 63.9 s), `tool_choice: none` (prompt 5854 = auto, no
  tool_calls, repeat cached 4096), live streamed tool call valid, fixed greedy hashes match `79b...` (6/6; one short
  case is run-to-run nondeterministic on the base image too). Full sparkDash run (<=60 °C gate before every step, 110
  waits): decode prose t0 73.7/109.8/132.3/157.0, prose t0.7 thinking 61.5/84.2/100.1/113.2, code t0
  117.4/149.6/166.0/162.4, code t0.7 thinking 67.1/95.0/110.5/122.2 aggregate tok/s x1-x4; prefill 4K/8K/16K/32K/
  64K/128K/256K 3,256.2/3,177.1/3,262.4/3,319.3/3,243.0/3,135.8/2,993.9 tok/s. README tables updated.
- **Rejected (evidence under `runs/perf-followup-2026-12-19/`, not in base `cf3cbaa`):** pinned Engram row buffers
  (removed the 23.7 ms host enqueue wait, throughput unchanged); draft scheduling knobs (no repeatable win,
  `DRAFTS=0` reference quantified); exact-R Engram decode kernels (fixed-R round times unchanged within noise,
  natural prompts flat). See `runs/perf-followup-2026-12-19/OVERNIGHT_REPORT.md`.


## 2026-12-19 — performance investigation (`perf/ds41-perf-investigations`)

Branch `perf/ds41-perf-investigations`, forked from `develop-1214` at `9a6a8d5` (`develop-1214` is not modified).
Full method, profiles and evidence: [`docs/perf-investigations.md`](docs/perf-investigations.md); receipts in
`runs/perf-investigations-2026-12-19/` on the Spark head.

- **Streaming draft telemetry fix** (`4dccdb1`): `tools/sparkdash_bench.py` and `tools/bench.py` now read the stream's
  final top-level `speculative`/`tensorfold` blocks, so every decode wave/run reports `drafted`, `accepted`,
  `accepted_over_drafted`, `rounds` and `tokens_per_round` (the previous `None` was a field-name mismatch, not missing
  server data). The benchmark requests and prompts are unchanged (sparkDash `MiaAI-Lab/sparkDash` `1a728d0`).
- **Controlled FP8 Engram A/B** (same image `a99e3824e415`, `ENGRAM_WKV_FP8=1` vs `0`, sparkDash protocol, fresh salts,
  ≤60 °C cooldown before every measured step/rep): greedy decode FP8 on won **prose t0 +11.0/+11.4/+11.0%** at x2/x3/x4
  (x1 +0.9%), **code t0 +3.3/+2.0/+1.9%** at x1/x2/x3 (x4 −0.2%); prefill was flat within noise (4K +0.5%, 16K −1.1%,
  128K +0.2%, 256K −0.1%; one 64K on-arm pair 2,856.8/3,200.5 tok/s skewed the median). Fixed-draft (R=4/8/12/16) rounds
  isolated the kernel: FP8 decode is 0.3–1.0 ms faster per round than BF16 (42.58 vs 42.83, 60.66 vs 61.69, 79.48 vs
  80.41, 93.96 vs 94.67 ms). Stochastic t0.7 thinking medians were mixed because token trajectories/acceptance differ.
- **Profile** (`RANK1_PROFILE=2`, code t0 x4 + 128K/256K prefill): rank-1 decode = 71.70 ms forward + 23.61 ms enqueue
  per shared round; prefill shares (155 chunks) = `moe` 31.3%, `attn` 29.9%, `engram` 14.4%, gathers 12.6%, mixes 11.7%;
  inside Engram, exchange was 55.7% of the synced stage time (`mm` 20.9%, gate 21.7%, upload 1.7%). The rank-1 round phase
  timer emitted `cuEventSynchronize: CUDA_ERROR_INVALID_VALUE` on graph rounds (307), though prefill phase timings and
  requests were valid.
- **Decode kernel/prefill-switch experiments (not adopted):** small-M QMMA decode (`QMMA_R=1`) was noise-level vs the
  scalar kernel in fixed-R rounds (42.11/61.06/78.67/93.85 ms at R4/8/12/16) and adds lossy X quantization; L2 policy
  (`evict_first` vs cached vs `evict_last`) and valid wide-tile kernels were neutral; `TF_FILL_CHUNKS=0` was neutral;
  `TF_DS_ENGRAM_LEAD=1` was ~+0.5% (within noise) and stays off.
- **Adopted `zig/patches/0089-dsv41-engram-bf16-exchange.patch`** (`6410dd8`, always on): the Engram projection is bf16
  before widening, so keep it in bf16 (`ch.plain_tmp`), exchange bf16 instead of fp32 across the two ranks (half the
  bytes), skip the bf16→f32 widening, and sum with new `tf_ds_add2_bf16_b16_kernel`/`_gather_kernel` producing the same
  `bf16(g0+g1)` bits. Covers both FP8 and BF16 Engram paths and both full-projection and dedup paths on TP2.
  Spark A/B/A prefill (sparkDash, cooldown, fresh salts): 64K **3,254.6** vs 3,142.5/3,205.0 (**+2.5%** mean), 128K
  **3,093.5** vs 3,038.6/2,989.2 (**+2.6%**), 256K **2,935.9** vs 2,876.9/2,878.1 (**+2.0%**) tok/s. Greedy fixed-prompt
  hashes are byte-identical with/without the exchange, including a repeated-prompt prompt exercising the dedup path.
- **Final image `tensorfold-dsv41:exl3-tp2-79b541ef974c`** (`tf.patches=79b541ef974c`, old images kept): host
  `zig build test` **23/23 steps, 652/652 tests passed**; smoke, `validate.py` (8/8), `toolcheck.py`, `needle.py`
  (194,871 tokens, CORRECT), `tool_choice: none`, and a live streamed tool call all pass. Full sparkDash run on this
  image refreshed the README tables: prefill 4K/8K/16K/32K/64K/128K/256K **3,240.3 / 3,242.9 / 3,316.3 / 3,327.1 /
  3,245.9 / 3,087.7 / 2,920.1 tok/s** (TTFT 1.45/2.71/5.12/10.03/20.37/42.63/89.95 s; **+0.7/+1.1/+2.0/+4.9/+4.0/
  +2.9/+4.8%** vs the previous README table, TTFT −1.4…−4.7%); decode 1/2/3/4 streams prose t0 **72.5 / 110.2 / 131.6 /
  157.5**, prose t0.7 thinking **61.9 / 84.4 / 100.6 / 113.0**, code t0 **118.3 / 151.5 / 166.7 / 162.0**, code t0.7
  thinking **67.6 / 95.6 / 111.1 / 121.8** aggregate tok/s (unchanged by `0089`, within run-to-run noise).

## 2026-12-19 — prefill/decode backports on `develop-1214` (`0086`–`0088`)

Branch `perf/ds41-prefill-decode-ports` (from `develop-1214` at `e6cdc26`). The complete `0001`–`0088` series applies
cleanly to a fresh `fbbc971` checkout; host `zig build test` passes **652/652** (`23/23 steps`) on the Spark pair.

- **`zig/patches/0086-server-tool-choice-none-keep-prompt-tools.patch`** (port of TensorFold PR #277): `tool_choice: "none"`
  (OpenAI `"none"` and Anthropic `{"type":"none"}`) keeps offered tools in the rendered prompt so toggling `auto`/`none`
  keeps the session prefix cache warm, while `tool_specs.active` still hides tools from the reply. Adds
  `tool_specs.rendered`, `chat.Input.prompt_tools`/`renderedTools()`; prompt rendering, system-prefix length, `tools_json`,
  prompt byte estimate, `/tokenize` and Anthropic `countTokens` use rendered tools; host test in `tool_specs.zig`.
  No switch; always on. Spark checks: `auto`/`none` prompt tokens equal 5876; repeated `none` cached 4096 tokens.
- **`zig/patches/0087-dsv41-dsml-orphan-param-recovery.patch`** (port of TensorFold PR #262 parser recovery + lane-host test
  fix): whole and streaming DSML parsers skip self-aborted orphan parameter openers (`<｜DSML｜ parameter name<|/dev/null>`,
  no `="`) when valid parameters follow and reject/hold an invoke whose only opener is an orphan, for both DSML spellings;
  tests in `tool_parse_test.zig` and `tool_stream.zig`. Includes the live streaming fix: `nextParamOrOrphan` waits when
  `limit == null` and no opener is visible yet, avoiding a null-unwrap panic in `tool_stream.zig`. Also fixes the
  prefill-interleave slice test in `lane_host.zig` (records `w.host.core.steps` instead of `w.target.rounds`). No switch;
  always on. PR #262's kernel optimizations (`router_gemv`, `x3ld_epi`, `top_k` Markov) are not ported because those
  kernels are absent from the develop-1214 kit/Triton engine.
- **`zig/patches/0088-dsv41-engram-fp8.patch`** (port of TensorFold PR #263 / main `0114`): new
  `zig/kernels/cuda/engram_fp8.cu` + `zig/src/families/dsv41/engram_fp8.zig` add a load-time BF16→E4M3 + per-row FP32
  scale quantizer for `.engram.wkv.weight`, streaming FP8 decode kernels (`R <= 16`), and dynamic-X quantizer + QMMA.16832
  prefill kernels (`R > 16`), wired through `ops.engramFp8Gemm`, `prompt.zig` scratch `engram_xq/xs`,
  grouped/`mmRows`/`groupedRotated`/`dedupProjectSafe`/`linearBytes`, `weights.zig` upload quantization,
  `build/cuda.zig` and `src/cuda/kernels.zig`. `ENGRAM_WKV_FP8=1` is now the default (lossy, source PR cos ~0.9996; 0 keeps
  the BF16 cuBLAS plain path). The native CUDA Engram gate was compiled and proven bit-exact against Triton, but measured
  1.4–3.1% slower cold prefill and slower multi-stream decode on the Spark pair, so it and the `CUDA_FUSE_DEC` knob were
  removed; the kit's Triton `_engram_gate` remains. PR #263's `x3seg.rot_in`/`router_group_rot` have no develop-1214
  counterpart and are not ported; PR #257 selective experiments are not implemented.
- **Recipe and config**: `scripts/config.sh` adds `ENGRAM_WKV_FP8` (default `1`), mapped to `TF_DS_ENGRAM_WKV_FP8`;
  `start.sh` validates it as `0`/`1` and forwards it to both ranks; `.env.example` and the Spark `.env` set
  `ENGRAM_WKV_FP8=1`. `README.md`, `docs/configuration.md`, `docs/prefill-decode-ports.md`, `zig/patches/README.md`,
  `docs/prefill-decode-ports-test-plan.md` and `tools/validate.py` updated; `tools/validate.py` now sends the API key from
  `API_KEY`/`API_KEY_FILE`.
- **Spark validation (2026-12-19)**: final image `tensorfold-dsv41:exl3-tp2-08d56e64eded` built, copied to the worker and
  started; smoke, `validate.py`, `toolcheck.py`, `needle.py`, streaming tool calls, `tool_choice: none`, and host tests pass.
  Prose/coding A/B (25 non-thinking tasks + 10 thinking-on tasks, production FP8 MoE/dense on): FP8 Engram 16/16 coding,
  23/25 total, 10/10 thinking-on, no regression vs `ENGRAM_WKV_FP8=0`; 8/25 non-thinking responses differed textually,
  mostly prose wording. Cold prefill **+1.3–2.1%** tok/s and TTFT −1.3 to −2.0% vs Triton-gate default; single decode
  +2.8%, multi-stream mixed (x2 −6.4%, x4 −12.7%), errors 0. Receipts under `runs/prefill-decode-ports/`.
- **README benchmark harness**: added `tools/sparkdash_bench.py`, recreating the sparkDash protocol
  (`MiaAI-Lab/sparkDash` `1a728d0`) used for the README decode/prefill tables: prose/code x temperature
  0/0.7 x thinking off/on (top_k 20, concurrency 1-4, 5 reps, 400 tokens) and prefill 4K-256K with
  sparkDash repeats, warmups and overhead calibration. The script waits for both Sparks' GPU
  temperatures to drop to <=60 C before every warmup/calibration/measured request (configurable
  `--max-temp-c`), logs the cooldown waits, and prints markdown tables for refreshing README numbers.
  The Spark skill now requires thermal cooldown before timed tests via `spark-cool.sh` or the script.
- **README numbers refreshed (2026-12-19)**: full sparkDash-protocol run on image `a99e3824e415`
  (`ENGRAM_WKV_FP8=1`, Triton `_engram_gate`, FP8 MoE/dense on, <=60 C cooldown before every measured
  request): prefill 4K/8K/16K/32K/64K/128K/256K **3,218.7 / 3,208.2 / 3,250.5 / 3,172.6 / 3,122.3 /
  3,001.7 / 2,786.0 tok/s** (TTFT 1.47/2.76/5.24/10.53/21.19/43.87/94.30 s); decode 1/2/3/4 streams:
  prose temp 0 **74.4 / 110.7 / 134.0 / 158.6** aggregate tok/s, prose temp 0.7 thinking **62.1 / 85.0 /
  99.8 / 114.0**, code temp 0 **118.6 / 151.5 / 167.2 / 161.5**, code temp 0.7 thinking **67.8 / 95.8 /
  109.0 / 122.7**. Delta vs previous README table: decode mixed-stream aggregate up to +29.6% (prose t0 x2),
  code t0.7 thinking +6.5-11.3%, single-stream prose t0 +8.8%; prefill +4.0% at 4K, +2.1-2.3% at 8K-16K,
  within noise (-1.1%..+0.5%) from 32K-256K.
- **Recipe tests:** `scripts/test_scripts.py` (35 tests) and `tools/test_pool_settings.py` (2 tests) pass, including
  validation and both-rank forwarding of `ENGRAM_WKV_FP8`; the other Python recipe tests pass except
  `scripts/test_ablit_stock_dtypes.py`, which needs torch/safetensors in the serving image (not installed on the Pi).
  The locale test picks an installed UTF-8 locale (`en_US.UTF-8` is absent on this Pi).

## 2026-12-17 — ds41-fast Engram dedup and strided indexer split (`0084-ds41-prefill-ports`)

- **Engine patch `zig/patches/0084-ds41-prefill-ports.patch`** (applies cleanly after `0083`; 71 patches in the series with `0085`):
  - **Exact 4-gram Engram row dedup** (`engram_dedup.zig`, `TF_DS_ENGRAM_DEDUP=0` disables; unset or `1`: auto
    with ds41's thresholds, at least 32 rows saved and at least 5% saved): positions with the same padded 4-gram
    tuple read/decode (and, when the projection path class is unchanged, project) one unique row; the TP2
    exchange all-gathers only unique rows in place and the new `tf_ds_add2_bf16_gather_kernel` expands the exact
    `bf16(g0+g1)` to every chunk row. Plain cuBLAS linears and path-class boundaries keep the full projection
    call, so bits are unchanged. Works with `ENGRAM_PACKED=1` or `0`.
  - **Strided balanced indexer row split** (`TF_DS_IDX_SPLIT`): when the chunk starts early enough for the causal
    `vis` scan to vary across its rows (`n * 8 >= start`), whole row-block segments are assigned in balanced
    outer/inner pairs to the two ranks instead of contiguous halves; long-context chunks keep the existing
    contiguous-halves exchange. Selections are exchanged in place/unpacked and are bit-identical to the
    replicated path. The existing gate and threshold are unchanged (`TF_DS_IDX_SPLIT=1` enables every eligible
    chunk; unset = chunks ending at 65,536+ compressed keys; `0` off; both ranks must agree).
  - Carries the four-line `decodeLaunches` test-call fix so `zig build test` compiles.
- **Test-suite fix `zig/patches/0085-test-suite-portability.patch`** (test-only): the spill O_DIRECT short-write
  hooks retry through a buffered descriptor instead of issuing an invalid unaligned O_DIRECT pwrite; the store
  transient-recovery check uses self-referential symlinks (ELOOP) instead of `chmod 0` so it runs as root too; the
  lanes KV-shard move expectation follows the shard grid's 2,048-row blocks. `zig build test`: **651/651 passed**.
- **Enabled in `.env` / `.env.example`:** `TF_DS_ENGRAM_DEDUP=1` and `TF_DS_IDX_SPLIT=1` (both ranks).
- **Contribution rule:** `CONTRIBUTING.md` (linked from README and the PR checklist) requires `zig build test` to pass
  100% with zero failures on every code/patch change before push/merge.
- **Tested on the pair (12-17, 1214 EXL3 v3, `PARALLEL=4`, production FP8 paths):** patch applies cleanly and the
  image builds and boots on both ranks; smoke/validate/toolcheck/needle pass; FP8-off `exact.py` is 31/31
  identical to the old image (and 31/31 identical with `TF_DS_IDX_SPLIT=1`); the targeted repeated-prompt dedup
  check is bit-identical with dedup on vs off. Speed: dedup cold repeated prompt −3.7…−9.0 % prefill time;
  `TF_DS_IDX_SPLIT=1` vs unset 32K/64K/128K −1.3/+1.6/+4.4 %. L2 eviction hints and expert-local N-major MoE
  work order evaluated on the same development branch were not adopted (no measured gain on the pair; the
  N-major order also changes FP8 MoE atomic order).

## 2026-12-16 — packed Engram shards (`develop-1214-engramm`, `ENGRAM_PACKED=1` default)

- **Ported the `develop` Engram repack to this recipe**: `zig/Dockerfile` builds the host-only upstream
  `tf-dsv41-engram-pack` (ashhart/TensorFold @ `83b5b7f`, `ENGRAM_PACK_REF`), and `scripts/prepare.sh` packs the two
  base-model Engram tables per rank into `engram-l1-r{0,1}of2.bin` and `engram-l14-r{0,1}of2.bin` (~94 GiB a Spark,
  4 KiB header + 264-byte rows of 256 E4M3 values + 8 E8M0 scales, only the rank's hash-column rows), verifying sampled
  rows against the release. The full source shards stay in `HF_CACHE` on the head; the worker packs directly from the
  NFS volume (no head staging).
- **Engine patch `zig/patches/0083-engram-packed-shards.patch`**: reads packed per-rank shards when
  `TF_DS_ENGRAM_PACKED=1` (recipe `ENGRAM_PACKED`, default 1): `Tables.openPacked` checks header/span/file length,
  `EngramHost.init` checks the span against the rank's hash columns, the pool and AIO read one 264-byte record per row
  instead of a weight read plus a scale read, and `rank_identity` fingerprints the packed layout by layer/total
  rows/row bytes (the two ranks' shard names and spans differ). `ENGRAM_PACKED=0` keeps the original safetensors reader
  unchanged. The packed bytes are the same FP8 values; replies must be identical.
- **Recipe**: `ENGRAM_PACKED` (0|1, default 1), `ENGRAM_PACK_LAYERS` (default `1,14`), `ENGRAM_PACK_REPO/REF`; defaults
  for `HEAD_ENGRAM_DIR`/`WORKER_ENGRAM_DIR` become `.../engram-<rev>-r0` and `.../engram-<rev>-r1` when packed; the
  prepared marker includes `ENGRAM_PACKED`, `HEAD_ENGRAM_DIR` and `ENGRAM_PACK_LAYERS`; `start.sh` preflights both ranks'
  packed shards; `port_engram_check` compares the normalized packed layout; docs in `docs/engram-pack.md`.
- **Disk**: worker ~94 GiB packed instead of ~203 GB full copy (old full copy can be removed after a verified start);
  head keeps the ~203 GB source in `HF_CACHE` plus ~94 GiB packed rank 0. `ENGRAM_PACKED=0 ./start.sh restart` rolls back.
  Not run on the pair yet; local Zig host tests cover the packed reader, AIO path, span validation and fingerprint
  layout.

## 2026-12-15 — fix image input on the 1214 chat template

- **Removed the string-`content` and user text-block `<｜deepseek_image｜>` guards from `model/chat_template.jinja`**
  (`adopt/2026-12-15-image-template-guard`). The engine's `messages.normalizeImages` flattens an image content array
  into a string holding `<｜deepseek_image｜>` and hands that string to the template; the official 1214 template
  raised `Message content contains image special token …` on every image request (OpenCode, Hermes, raw curl). The
  1017 template had no guard, so images worked there. Client text is still masked by `0028` and escaped by
  `normalizeImages`; offline render: image placeholder passes, text-only output byte-identical.
- Template-only: image `8da86416bb79` is unchanged and no spill namespace resets. The template's sha256 is in
  `prepared_state`, so `prepare.sh` re-links the served folder before the next restart.

## 2026-12-14 — repoint the recipe to DeepSeek-V4.1-Flash-1214 EXL3 v3; drop EAQ v1.1

- **Default checkpoint is now `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` @ `8aa45ea4`** (41 shards,
  ~198 GiB; 2.5-bit routed experts in layers 18-25; plain F16 compressor/indexer/Engram linears; renamed
  `markov_w1`/`markov_w2` Markov head). Engram's n-gram embedding tables are still read unquantized from the
  1214 base model `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa` shards 47/48 (~203 GB): the EXL3 pack carries
  the Engram projections (`q_weight`, `k_weight`, `wkv.weight`) but leaves out `embed.weight`/`embed.scale`.
- **Earlier 1017 EAQ v1 remains selectable** with `MODEL_ID=Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`
  (pins `45ee5d0f` and 1017 Engram `1bae0e10` automatically). **EAQ v1.1 support and the `EAQ_V1_1` variable are
  removed** (it was never used; its pin and docs are gone).
- **New patches:** `zig/patches/0082-exl3-v3-plain-f16.patch` and `zig/patches-inputs/0003-exl3-v3-plain-f16.patch`
  accept plain F16/BF16 `.weight` linears, including sliced Engram `wkv` (`prefix|cols|rows|weight` keys), widen
  F16→BF16 on upload, and alias the renamed Markov head tensors. Old EXL3-only/EAQ packs are unchanged. Both patches
  apply after the existing series and compile in the container; rank-cache indexing was checked against the 1214
  headers and the old 1017 snapshot.
- **Chat template and recipe updates:** `model/chat_template.jinja` is the official 1214 template; `scripts/config.sh`,
  `prepare.sh` (1214 Engram shard sha256/sizes), `start.sh`, `.env`/`.env.example` comments, tools defaults, docs and
  tests are updated. Data stays in revision-keyed separate folders: head `tensorfold-dsv41/8aa45ea4`, worker
  `rank-cache-8aa45ea4` + `engram-1589ebaa`; the old `45ee5d0f`/`1bae0e10` folders are untouched.
- Derived image is `tensorfold-dsv41:exl3-tp2-8da86416bb79` (68 engine patches, 3 inputs). Uncommitted working tree;
  live server still runs the 1017 EAQ v1 image until `prepare.sh`/`start.sh` are run for the 1214 model.

## 2026-12-14 — adopt `0081-prefill-robustness`, T26/T27 off; 27-branch perf run recorded

- **`0081-prefill-robustness` adopted** (ported from bertholomus/TensorFold `a8ff91e07`, issue #31, and the 4-Spark `0040`). An aborted stretch capture now joins its side/prefetch forks before `cuStreamEndCapture`, so a cancelled long prefill reports the body's own error instead of CUDA 904 and does not leave a stuck fork; a draft graph the cache owns is not freed under a live map entry. Tested on `e6f03f0d54ad`: three 157,103-token cold prefills cancelled mid-capture (no 904/stuck fork), the next request `DEPLOYMENT OK`, full 157K request completed; `exact --streams 4` 31 cases/0 failed, `toolcheck`, `validate` 8/8, `needle 128K` CORRECT. No reply bits change.
- **`TF_DS_T26_KEYED_DRAFT=0`, `TF_DS_T27_DEVICE_DRAW=0` adopted** (they had been 1 since 11-13). Sampled A/B (temp 0.7, top_k 20, 5×256 tok): off 58.46/83.15/116.37 tok/s at 1/2/4 streams vs on 57.66/83.12/114.71 and 57.23/82.54/114.61 — the author's +4.6–7.2 % does not reproduce on this EAQ v1 pair; off is equal-or-better. Greedy unchanged.
- **Image `e6f03f0d54ad`** = 66 patches + `0081` (was `4862ed41cd58`). The rebuild opens a new empty `native-spill-*` namespace (`keep_builds=1`); the worker image is copied by `prepare.sh`.
- **The 27-branch perf run (12-14) is recorded**: 1 keep (`0081`), 7 config rejects (`PASS_FROM=0`, `ENGRAM_LEAD`, `SOLO_OVERHEAD`, `NO_COPIES`, `ROUND_MS`, `rdma-poll-every`; T26/T27 off is the seventh policy change), 1 settled reject (`moe-96row-accum`), 4 blocked (`indexer-rb2` AOT variant, `sparse-core-fp4`, `indexer-fp4`, `rdma-gpudirect` peer-memory), 14 needs-follow-up. Evidence: `perf/*` branches' `runs/perf/<branch>/REPORT.md` and `docs/perf/PERF-RUN-RESULTS-2026-12-14.md` on `perf/plan-2026-12-13`. `LOCAL.md` §5/§6.2/§6.1 carry the numbers.

## 2026-12-12 — cleanup: the served series is 66 patches; no perf artifacts

- Dropped the rejected experiment patches `0076` (Engram dedup/prefetch), `0077` (FP8 MoE tuning), `0078` (96-row gu tile) and the profile-only `0080` (prompt sub-phase timer). Their switches were off/absent; no serving behavior changes.
- Kept `0052`/`0053` even though their switches are off: `0054`/`0055` were generated on them, `0070` uses `0052`'s `fill_mid_chunk`, and `0073` imports `0053`'s `expert_prune.zig`.
- The tree derives `exl3-tp2-4862ed41cd58` (66 patches), down from `e67936a3ac59` (70). The live serve stays on `e67936a3ac59`; no rebuild/restart. A rebuild would open a new empty spill namespace.
- Docs: removed links to the dropped `runs/perf/` and `docs/perf/` artifacts; the measurements stay in this changelog and the README performance table.
- Host tests: `0076` also carried a four-line `decodeLaunches` fix for `0075`; this branch does not carry it, so `zig build test` needs that fix. The image build (`install native`) is unaffected.

## 2026-12-10 — kernel-branch run: `ENGRAM_AIO=0` adopted, eleven kernel investigations recorded (none adopted)

> This fork cuts no tags: `develop` is what the pair serves, so its commits are released here.

- **`ENGRAM_AIO=0` adopted** (the paced reader pool instead of one Linux-AIO O_DIRECT queue; Archmonger's fork,
  HelloTianxu's E-ENGRAM-01). Same image, A/B in both orders, `cached=0`: cold 128K prefill **44.565/44.597 s →
  43.329/43.137 s = +2.9/+3.3 %**, each arm's two boots within 0.5 %; 8K +4.2 % on medians, 32K/64K flat; decode,
  memory, KV and pool unchanged; no rebuild. `.env.example` and `scripts/config.sh` carry it; the upstream +19.5 %
  came off a 1.77k tok/s baseline and does not transfer. Measured on the pair; details in this entry.
- **The kernel harness is fixed and now the measurement base**: `parse_profile.py` summed only the top-level
  phases, so `attn` read 0.02 ms and the `a_*` shares ran to 161,466 %; the timer records flat intervals, so the
  pass is now `TOP + the attention group` (128K: 1,335.0 ms, `attn` 423.3 ms = 31.7 %, which closes to the bench's
  47 s TTFT within 1 %). The capture waits for a new container before trusting `/health`, polls for the record,
  and `--diff A.json B.json` prints the per-phase A/B table.
- **Prompt phase shares on this image (128K, `RANK1_PROFILE=2`)**: `engram` 15.0 %, `moe` 30.0 %, `attn` 31.7 %
  (`a_core` 116.5 ms / 27.5 % of attn, `i_s` 123.4 ms / 29.1 %), mixes 11.7 %, gathers 11.1 %.
- **Eleven investigations, none adopted**:
  - `perf/sparse-core-bf16`: the scalar scaffold was replaced by a real MMA kernel (256 threads, keys dequantized
    once a 32-key block and reused by the 16 heads, `mma.m16n8k16` for QK^T and P·V, 2 CTAs/SM, engine self-check).
    It matches the AOT on the window/sink/softmax path (**cos 1.000000, rms 7.6e-4**) but not on the compressed-KV
    FP4 layout (15 hypotheses, cos 0.02–0.83) and is **+38 % on the pass (≈5× slower on `a_core`)**.
  - `perf/sparse-core-fp8`: the FP8 E4M3 `m16n8k32` ceiling is **209 TFLOPS** on one Spark (bf16 104.5). The
    sparse core is not MMA-bound, so FP8 cannot recover it.
  - `perf/indexer-profile`: `i_s` 55.5 → 124.3 ms from 64K to 128K (4.7 → 9.4 % of the pass).
  - `perf/indexer-batched`: the 4-row kernel is exact against a CPU reference (cos 1.0000000) but mismatched on
    the same FP4 layout and **+0.1 % overall** when forced on.
  - `perf/indexer-fp8`: the FP8 ceiling bounds the indexer at 1.47× (it already runs at 68 % of the bf16 ceiling).
  - `perf/moe-tail-profile`: the 1.467× gu traffic is last-tile padding; a 96-row tile is **1.500× (worse)**, and a
    32-row tile (1.233×) is the only traffic win.
  - `perf/moe-smem-accum` (−2…+7 % round-trip) and `perf/moe-fp16-accum` (+2.6…2.9 % accumulator): both would
    unlock a 96-row tile, which loses traffic → no-go.
  - `perf/mix-fp8-probe`: the mHC mixes are 11.7 % of the pass with **zero HMMA** (2-warp fp32 kernels with
    25–168 barriers, an iterative Sinkhorn) → no FP8 mHC.
  - `perf/engram-kernel-probe`: Engram is 15.0 % of the pass with **58 % of it the inter-Spark exchange** → a
    communication question, not a kernel.
- **Performance today** (`POOL=3276800`, `ENGRAM_AIO=0`, image `e67936a3ac59`): prefill 2,918.7 / 3,154.1 /
  3,160.6 / 2,915.4 tok/s at 8K/32K/64K/128K (`tools/bench.py`, `cached=0`); sparkDash decode prose temp 0
  **78.5 / 109.4 / 160.0** at 1/2/4 streams, code **113.2 / 147.8 / 174.0**. `toolcheck` OK, needle 103,034 tokens
  CORRECT. Details in [README's Performance section](README.md#performance) and
  [`docs/measurements.md`](docs/measurements.md).

## 2026-12-06 — official sparkDash run on the headless 1M-window config

> This fork cuts no tags: `develop` is what the pair serves, so its commits are released here.

- README and `docs/measurements.md`: the official sparkDash tables are refreshed from a run on the headless pair
  (image `e67936a3ac59`, both GPUs capped at 2,200 MHz) with the [`.env.example`](.env.example)
  configuration — `CONTEXT=1048576`, `POOL=2236416`, `PARALLEL=4`, `MAX_TOKENS=65536`, spill 64 GiB, FP8 MoE and
  dense projections on. Prefill 4K/8K/16K/32K/64K/128K/256K **2,862.4/3,054.1/3,076.5/3,138.6/3,135.3/2,837.4/2,705.1
  tok/s** (TTFT 1.62/2.87/5.52/10.63/21.10/46.39/97.10 s); decode at 1/2/3/4 streams: prose temp 0
  **73.1/73.3/102.5/125.4** tok/s, prose temp 0.7 thinking **67.5/91.6/107.1/118.8**, code temp 0
  **115.9/140.0/155.2/148.8**. The previous official run (2,200 MHz, `CONTEXT=524288`, head with a desktop) and the
  side-by-side delta are kept in `docs/measurements.md` *Official sparkDash runs*: prefill **+31.0-46.8 %**, TTFT
  **-23.9…-31.6 %**. The per-patch measurement sections moved out of README and `docs/measurements.md` into the
  entries below.
- **Correction (same day): the 2/4-stream prose cells above were the `TF_DS_T25_DRAFT_CAL=0.05` collapse, not the
  engine.** With the calibration off the same cells read prose temp 0 **78.9/107.7/132.1/152.7**, prose temp 0.7
  **64.1/96.8/110.0/123.9**, code temp 0 **113.3/143.7/163.9/161.2** and code temp 0.7 91.1/115.1/129.2/134.1
  (image `e67936a3ac59`, 5 reps, live config); i.e. decode within 4 % of the previous run instead of -19…-34 % at 2
  and 4 streams. `.env`/`.env.example` now carry `TF_DS_T25_DRAFT_CAL=0`. Mechanism: one-draft shared rounds, a
  first-observation hard set to the 0.2 floor, then a lock at zero grants (one token a round).
  See `LOCAL.md` §3.38.

## 2026-12-06 — prompt sub-phase timer (`0080`), Phase B attribution

> This fork cuts no tags: `develop` is what the pair serves, so its commits are released here.

- `zig/patches/0080-prompt-subphase-timer.patch` (no switch; a `RANK1_PROFILE=2` profile): the prompt pass's
  `attn` bucket is split into the five MLA projections' stages. `prompt.attention` marks `a_in` (wq_a + wkv +
  q-norm), `a_q` (wq_b + RoPE), `a_x` (the window keys and the compressed layers' compressor), `a_idx` (the
  indexer: `i_p` the query and projected rows, `i_s` the scores, pool and selection, plus the padding), `a_core`
  (the FP4 sparse core and the output RoPE) and `a_woa` (the ring scatter, `wo_a`, `wo_b`) through a small
  `prompt.Marks` interface `model.zig` adapts to `round.PhaseTimer` (`prompt.zig` cannot import `round.zig`).
  The chunk's `prefill_phases_ms` reports them; unset, nothing is recorded. Measured on this pair (image
  `e67936a3ac59`, `TF_DS_LINEAR_FP8=1`, one size a boot): of `attn`, at 8K/64K/128K the projections are
  54.0/47.3/40.2 %, the indexer 6.5/18.5/**30.8 %** (its scores 4.2/16.8/29.3 %), the sparse core
  37.2/32.2/27.5 %, the keys 2.2/1.9/1.6 %. Of the pass at 128K: indexer 8.5 %, sparse core 8.0 %.

  | `attn` sub-phase | 8K | 64K | 128K | share of `attn` at 128K |
  | --- | ---: | ---: | ---: | ---: |
  | `a_in` (wq_a+wkv+q-norm) | 16.1 | 35.6 | 38.8 ms | 9.2% |
  | `a_q` (wq_b+RoPE) | 16.5 | 31.2 | 33.5 ms | 7.9% |
  | `a_x` (keys + compressor) | 3.0 | 6.1 | 6.7 ms | 1.6% |
  | `i_p` (index query/rows) | 3.1 | 5.8 | 6.4 ms | 1.5% |
  | `i_s` (index scores/top-k) | 5.8 | 55.5 | 123.9 ms | 29.3% |
  | `a_core` (FP4 sparse core) | 51.2 | 106.7 | 116.4 ms | 27.5% |
  | `a_woa` (scatter, wo_a, wo_b) | 41.7 | 90.1 | 97.7 ms | 23.1% |

  `attn` is 20.6/25.6/29.1 % of the chunk at 8K/64K/128K; the indexer scales with the history (scores x21 from 8K to
  128K), the sparse core x2.3.

- Phase B verdict: the indexer's scoring is a tensor-core GEMM
  already at ~142 TFLOPS on FP4 keys (no cheap shape axis in the kit: one `_index_score_rows` shape, RB=1,
  BN=64, 1 warp), so a 2x needs different math; the sparse core is the dequant/softmax-bound kernel and the
  better next target (it pays at every size). No kernel was written in this phase.

## 2026-12-06 — FP8 E4M3 dense MLA projections (`0079`, on in the example `.env`)

> This fork cuts no tags: `develop` is what the pair serves, so its commits are released here.

- `zig/patches/0079-linear-fp8.patch` (new; the code default is off, the example `.env` pins
  `TF_DS_LINEAR_FP8=1`): the five MLA projections (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`) run their prompt GEMM
  on FP8 E4M3 tensor cores instead of the AOT Triton bf16 `_gemm`. `dense_fp8.cu` is a 128-row x 128-column tile
  (`mma.sync.m16n8k32.e4m3`, 3-stage k64 `cp.async`, 8 warps, 2 CTAs/SM, <= 43 KiB smem, 0 spills) that decodes
  the EXL3 `mul1` trellis in place with the same `dq_dispatch` the routed-MoE FP8 kernel uses (no fp16 `unpack`
  pass), quantizes `rot_in`'s rows per row (`max |xh| / 448`, stored in the `perm_a_16` fragment order) and runs
  the bf16 path's epilogue (`had_ff_post`: 128-point Hadamard, `1/sqrt(128)`, per-column `svh`, then the row
  scale). The dense trellises are 5 bits a value on layers 1-39 (`w16` 80), 6 on layer 0 (`w16` 96) and 4 on
  DSpark (`w16` 64); the kernel is instantiated for bits 1-6. The first two calls compare against the bf16 path
  (`cos >= 0.996`, `rms <= 0.08`) and any non-finite value, tolerance failure or launch error disarms to bf16
  for the process.

  Measured on this headless pair (image `19456b52ec91`, the same image off vs on, salt per boot, `cached=0`,
  spill 64, NCCL bundle, 2,190/2,184 MHz):

  | 8K/32K/64K/128K | 8K | 32K | 64K | 128K |
  | --- | --- | --- | --- | --- |
  | `TF_DS_LINEAR_FP8=0` | 2,688 | 2,918 | 2,943 | 2,688 |
  | `TF_DS_LINEAR_FP8=1` | **2,882** | **3,078** | **3,050** | **2,754** |
  | gain | **+7.2 %** | **+5.5 %** | **+3.6 %** | **+2.5 %** |

  Decode C1/m1/m2/m4 58.8/60.2/87.0/117.5 vs 59.3/59.9/85.1/118.9 tok/s; short TTFT 197/237/231 vs
  207/240/257 ms. The **KV reserve and pool are unchanged** (1,901 MiB display / 0 host, `POOL=2,236,416`); the
  arena is 3,073 MiB (the FP8 workspace is 20 MiB + 16 KiB and is only allocated when the switch is on).
  `validate` 8/8, `toolcheck` OK, `needle` 194,871 tok correct (71.8 s vs 74.6); not bit-exact. Self-check on
  the real layers: `cos` 0.999846, `rms_rel` 1.755e-2, `max_rel` 9.7e-4, both ranks. Bring-up (recorded so it is
  not re-introduced): the compare's dtype flag was inverted (a bf16 output read as fp32 -> illegal address), the
  A operand must be stored in the `perm_a_16` order, and the `m16n8k32` B registers are the two *k16 halves* of
  one n8 column (`(d0_0, d1_0)` in `dq_dispatch`'s outputs). Rollback: `TF_DS_LINEAR_FP8=0` and a restart; the
  bf16 path is untouched.

- `.env` / `.env.example`: `TF_DS_LINEAR_FP8=1` added (measured above). `.env.example` is the tracked
  best-performance env (AGENTS §2/§9).

## 2026-12-05 — FP8 E4M3 MoE prefill (`0075`, on by default); the mask-bits patch is withdrawn

> This fork cuts no tags: `develop` is what the pair serves, so its commits are released here.

- `zig/patches/0075-candidate-mask-bits.patch` **removed**. It bit-packed the candidate pool's u8 block mask
  (`u32 [cap, ceil(pool_ms/32)]`) for a 113 MiB smaller arena and cost 0.3-0.5 % prefill. The u8 mask is back:
  the prompt pass is 4,702 MiB of buffers in 1,913 MiB of shared regions and the arena is 3,053 MiB. The patch's
  measurement (mask 512 -> 64 MiB; `exact` 44/44 identical; 40/40 kernel checks) is kept in `LOCAL.md` §3.24 and
  the old changelog entry below.

- `zig/patches/0075-moe-prefill-fp8.patch` (**renumbered from the branch's `0076`; on by default**,
  `TF_DS_MOE_PREFILL_FP8=0` disables): the routed experts' prefill runs on FP8 E4M3 tensor cores. The engine's
  `group_count`/`group_place`/work-list scheduling is kept for the bf16 path; the FP8 path builds its own work list
  from `pick`/`wts`, feeds the reference `gu_kernel_fp8`/`dn_kernel_fp8` (EXL3 `mul1` trellis decoded with
  **codebook 2**, per-row Cauchy-Schwarz scales, `m16n8k32`; gate+up fused, the input rotation inside the kernel),
  and launches the shared expert as its own group because its K (4/5) differs from the routed experts' (2/3).
  The kernels are a torch-free fatbin (vendored ExLlamaV3 headers) driven by `moe_prefill_fp8.zig`; the first
  calls compare against the bf16 path on the real layers (`cos >= 0.996`, `rms <= 0.08`) and any error or
  tolerance failure disarms to bf16 for the process. The scaffold's `kCbMcg=0` was wrong — `mul1` is codebook 2.
  Host compile: 0 spills, 126-128 registers, `sm_121a`.

  Measured on this headless pair (image `35c3eeadf58b`, `POOL=2236416`, `PARALLEL=4`, spill 64, NCCL bundle,
  2,190/2,177-2,184 MHz, cold prompts, 3 reps, unique salt):

  | 8K/32K/64K/128K | 8K | 32K | 64K | 128K |
  | --- | --- | --- | --- | --- |
  | bf16 (`TF_DS_MOE_PREFILL_FP8=0`) | 2,227 | 2,400 | 2,428 | 2,258 |
  | FP8 | **2,694** | **2,929** | **2,954** | **2,698** |
  | gain | **+21.0 %** | **+22.0 %** | **+21.7 %** | **+19.5 %** |

  Decode 62.1 vs 61.1 tok/s; 2/4-stream aggregates 86.7/124.2 vs 89.6/123.7 tok/s; short TTFT
  190/240/260 vs 200/240/280 ms. The **KV reserve is unchanged** (1,901 MiB display / 0 host, pool 2,236,416;
  arena 3,053 MiB); the FP8 scratch costs ~0.1 GiB of MemAvailable (9.3-9.8/10.0 GiB). Quality: `validate` 8/8,
  `toolcheck` OK, `needle` 194,871 tok correct (74.6 s); FP8 is **not bit-exact** (`exact` 19/44 differ,
  recorded). Self-check on the real layers: `max_rel` 1.4-1.7e-3, `rms_rel` 3.0-3.3e-2, `cos` 0.9995.
  Rollback: `TF_DS_MOE_PREFILL_FP8=0` in `.env` (or the environment) and a restart; the bf16 path is untouched.

- `.env.example` added (tracked): the tested headless pair's values, `API_KEY=1` (the safe default; our live box
  runs open, `0`), a header saying this is the **headless** configuration and what changes on a machine that also
  runs a desktop. `TF_DS_MOE_PREFILL_FP8=1` is documented in `.env` and in the example.


## 2026-12-04 — `0075` (`117932e`), the served build

> This fork cuts no tags: `develop` is what the pair serves, so its commits are released here.

- `zig/patches/0075-candidate-mask-bits.patch` (always on when the pool mask is built): the candidate pool's per-row
  block mask is one bit a block (`u32 [cap, ceil(pool_ms/32)]`) instead of one byte a block, with bit variants of
  `pool_pick`/`apply_pool` (a word OR'd per picked block, the same -inf test and write, so the mask picks the same
  blocks); the u8 kernels stay for the decode path and the reference tests. This engine has no F32 `[n_comp, ubatch]`
  candidate mask (the indexer's scores are bounded by `key_elems` and the pool is applied in place), so the pool mask is
  the remaining analogue of llama.cpp PR #33495. On this pair (`POOL=2236416`, window 1,048,576, `chunk_rows=4096`,
  image `5f093eacf193`, 65 patches, spill 64, NCCL bundle, `PARALLEL=4`) the mask is 512 MiB -> 64 MiB, the pass's
  scratch 4,702 -> 4,253 MiB (shared regions 1,913 -> 1,800 MiB), the arena 3,053 -> 2,940 MiB and MemAvailable after
  the load 9.8 -> 10.2 GiB: the mask is sized
  from the window, not `POOL`, and region 1 is shared with the keys and Engram's scratch, so the arena moves by 113 MiB
  rather than by the mask's 448 MiB. `tools/exact.py` 44/44 identical, `toolcheck` and both smoke replies pass, cold
  prefill at 8K/32K/64K/128K 2,247/2,413/2,436/2,262 -> 2,235/2,409/2,424/2,256 tok/s (-0.5/-0.2/-0.5/-0.3 %, neutral
  on a fixed salt), and the new kernels match the u8 pair and a CPU reference on 10 shapes (40/40 checks, 0
  differences).

## 2026-12-02 — `develop` `c3af0ab`, the served build

> This fork cuts no tags: `develop` is what the pair serves, so its commits are released here.

- `scripts/local.sh.example` and `docs/configuration.md`: the measured prefill NCCL bundle — `NCCL_CROSS_NIC=0`,
  `NCCL_MAX_NCHANNELS=8`, `NCCL_BUFFSIZE=1048576`, `NCCL_LL128_BUFFSIZE=262144` — as an exported block; `scripts/nodes.sh`
  already forwards every exported `NCCL_*` to both ranks and keeps its own `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` and
  `NCCL_IB_GID_INDEX`. On this pair (image `9a3a1f100bf5`, `POOL=2236416`, `PARALLEL=4`, `SPILL_GIB=0`, 2,190/2,184 MHz,
  salt `perf-1202`) cold prefill at 8K/32K/64K/128K went 2,207/2,398/2,415/2,333 -> 2,240/2,436/2,454/2,373 tok/s
  (+1.5/+1.6/+1.6/+1.7%) against a second baseline boot, and 2,208/2,398/2,420/2,338 -> 2,242/2,432/2,457/2,372
  (+1.5/+1.4/+1.5/+1.5%) against the first, reproduced on a second bundle boot (2,241/2,428/2,452/2,368); decode and short
  TTFT were flat, `tools/exact.py` 44/44 identical, `validate`/`toolcheck` pass, `needle` 82.3 s correct, and neither rank
  logged an NCCL, memguard, stall or pair-broken event. The bundle is superadditive: no single variable reproduces it
  (`NCCL_CROSS_NIC=0` alone +0.1/0.0/+0.1/0.0%, `NCCL_MAX_NCHANNELS=8` +0.1/0.0/+0.5/+0.4%, the two buffers
  +0.3/+0.6/+0.7/+0.7%, `NCHANNELS`+buffers +1.5/+1.7/+1.6/+0.1%), and `NCCL_CROSS_NIC=0` is the only one that pays at 128K.
  `NCCL_PROTO` is left unset: `NCCL_PROTO='^LL128'` cannot be forwarded (`scripts/nodes.sh`'s allowlist refuses `^`, and
  `./start.sh` then stops before starting anything) and `NCCL_PROTO=Simple` measured neutral. Environment only — rollback is
  removing the four exports and restarting; no image change.

- `zig/patches/0074-ladder-checkpoints.patch` (always on): a long cold prompt pass keeps a prompt-cache state every
  64K tokens as it goes, so a client that cancels mid-prefill resumes from its last rung instead of restarting from 0.
  Ported from TensorFold 4x PR #53 / patch `0056` by atom2ueki onto this fork's `0073`: the 4x patch uses
  `keep_slack = window + chunk_rows`; here it is `window + resume_rows` so every rung lands on the 2,048-row cache
  grid. Non-cancelled passes pay only the extra `snapBytes` copies. On the 4x ring an 859,192-token prompt cancelled
  four times retained 0 tokens before; with rungs an 838,232-token prompt with two 120 s cancels banked 458,752
  tokens (7 rungs), the next attempt resumed there and completed, and a production 859,628-token session converged
  on first retry with later turns resuming at 858,112 and finishing in 0.6-6 s. On this pair, both GPUs capped at
  2,200 MHz (current 2,190/2,184 MHz), `CONTEXT=1048576`, `POOL=2236416`, `PARALLEL=4`, `MAX_TOKENS=65536`: a
  251,121-token prompt aborted at 90 s resumed at 196,608 on the retry (196,608 cached, rungs at 64K/128K/192K),
  TTFT 108.58 s -> 25.05 s (4.34x faster; 54,513 tokens at 2,176 tok/s against 2,313 tok/s for the full pass).
  Clean prefill on fresh servers, salt `clean-ab-2`, 3 reps, all cached 0: 8K/32K/64K/128K
  2,206/2,396/2,414/2,331 -> 2,207/2,402/2,418/2,335 tok/s (+0.07/+0.3/+0.15/+0.2%). Decode and multi-stream:
  59.34 -> 60.47 tok/s at one stream, 60.60 -> 60.88 at two, 69.37 -> 71.23 at four (aggregate 117.46 -> 120.63);
  those (+0.5% to +2.7%) are at the scale of the pair's -2.6% to +1.4% run-to-run noise. Method:
  `tools/bench.py --suite prefill --prefill-sizes 262144 --salt ladder-ab`; the first request was aborted at 90 s by
  closing the socket (`bench.py`'s `--timeout` is a socket read timeout and does not cancel the engine request), then
  the same salt was retried after 5 s. Rank 0 logged `resumed at 196608`, `kept 1`; `/metrics`
  `prompt_tokens_cached_total` went 0 -> 196,608. `tools/exact.py` 36/36 identical; `toolcheck` and `validate` pass.
- `zig/patches/0073-long-context-prefill.patch` (`TF_DS_PASS_ROWS` / `TF_DS_PASS_FROM`; the recipe's `PROMPT_ALIAS`,
  default 1, passes `TF_DS_PROMPT_ALIAS`): a prompt pass runs up to 4,096 rows from position 8,192 on (2,048 below it), on a 2,048-row
  resume grid, with the gate and indexer fp32 cuBLAS calls split at 2,048 rows and the host row tables sized for
  8,192; the Engram read-ahead is sized by the next pass, and a stepped pass runs on while nothing else waits.
  `TF_DS_PROMPT_ALIAS=1` puts the pass's large scratch in five shared regions: 1.9 GiB a node at 4,096 rows instead
  of 4.6 (the 2,048-row build's 2.5). Ported from BertholomusAI's two-node branch `deepseek-v41-zig-tp2`
  v0.7.1-v0.7.5 (commits `3bb1d042d`, `6456bf12d`, `42bcdeb97`, `1ec959ee0`, `37b7d2651`, `3befde133`,
  `bfa786f42`, `3b902fd21`); on their pair prompt 93,335 tokens went 2,136 -> 2,355 tok/s (+10%) and 128K
  2,428 -> 2,547 (+5%). The spill tier's block size stays 2,048 (the existing store) and the prompt cache's grid is
  that same 2,048-row resume grid, not the 4,096-row pass rows: a pass runs 4,096 rows, but its kept states land on
  the 2,048 grid, so a cache gridded on the pass rows would pass over a state kept at 6,144 (or 2,048). Extents stay
  4,096-aligned, so at `CONTEXT=1048576` / `MAX_TOKENS=65536` two full-window requests need `POOL >= 2236416`.
  Measured on this pair at `POOL=2236416`, `PROMPT_ALIAS=1`: prefill 8K 2,040 -> 2,177 tok/s (+6.7%), 32K
  2,075 -> 2,367 (+14.0%), 64K 1,884 -> 2,092 (+11.0%), 128K 1,842 -> 2,022 (+9.8%); TTFT down 6-12%. A cold
  re-measure on a fresh server with a different prompt set: 8K 2,133, 32K 2,327, 64K 2,388, 128K 2,277 tok/s, every
  request `cached 0`, 0 errors (that machine ran 12-14% faster than the A/B's after run, so the A/B is the honest
  code-only figure). The cache's grid is what makes the hits work: a state kept at 6,144 or 2,048 is found in memory,
  and the durable tier's longest point is asked for at all - on the 4,096 grid the tier's probe capped at 118,784, so
  a 120,832-token point was never requested. The same prompts after a restart: 128K 1.39 s (120,832 cached) instead
  of 66.57 s cold, 64K 1.25 s instead of 32.53 s.
- `zig/patches/0060-long-session-cache.patch` (unsharded placement, with or without spill): a cached prefix no longer
  evicts itself when its continuation needs more than half the pool and a separate copy cannot fit. Under pressure it
  grows in place, invalidating only idle states in the overwritten tail; live streams and loading restores are
  protected, and shared-prefix forks still copy when room exists. On a pair a controlled growing request went from
  0 cached tokens / 132.220 s to 282624 cached / 0.835 s; a shared-prefix test preserved 282624 tokens and returned
  the same output-token hash as a cold run, and the longer branch then restored 296960 tokens from spill. Replies
  matched the cold run's token hash in the tested case; this does not establish bit-identity for every workload. This
  is a partial fix: it helps when the prefix has room after it, while a prefix at the pool end can still fall back to
  a full prefill. The root cause — restore/keep placement reserving only the prefix, not the full continuation — is a
  follow-up. Unsharded only: #27 and #75 stay open. Includes three placement regressions (the claim test is not
  in this branch). Ported from PR #115 by aaa4xu, renumbered 0063 -> 0060 for this fork's series (applies after
  0059, before 0064).
- `zig/patches/0039-display-kv.patch` (recipe setting `DISPLAY_KV_MIB`, off by default): the KV caches go on the
  framebuffer a headless GB10 reserves at boot (a DRM dumb buffer on the card node, mapped above host pages in one
  span), so those bytes leave the host's `MemAvailable`; the tensors that fit go there, the rest stay on host pages.
  With `KV_SHARD=1` each rank's owner planes (its part's compressed codes and scales) are placed on the reserve
  first. Ported back onto this branch's series: the patch applies after `0038` as `0039`, and two `model.zig` hunks
  of `0053-expert-prune-cap.patch` are re-anchored onto its layout (`const max_world` before `Model`, the prune
  methods after `makeCaches`). Measured on this pair at `POOL=5218304`/`DISPLAY_KV_MIB=1792`: 1,791 MiB a rank on
  the reserve, 852 MiB left on host, `tools/exact.py` 39/39 identical.
- `DISPLAY_KV_CARD` is resolved per rank from `/dev/dri/by-path` unless set: `cardN` is not a stable name (the pair
  renumbered `card0` → `card1` on 11-06 and back on 11-16), so `start.sh` asks each Spark for its nvidia card and
  passes that node to that rank's container (`--device CARD:CARD:rw`), refusing before anything is stopped if it
  cannot find one.
- `zig/patches/0070-restore-after-drop.patch`, `0071-durable-lookup-reasons.patch` and
  `0072-restore-after-drop-test.patch` (`0070` acts with `SPILL_GIB`): a prompt pass whose kept state its own
  placement gave away for room asks the durable tier once, with its disk lookup open, and resumes at the durable
  point instead of computing the prompt from 0; a second loss the same way prefills as before, so a store that
  cannot serve the point does not loop. `0071` names why a durable lookup missed (`disk_queries`,
  `disk_rejected_*`), and `0072` adds host tests on the fake tier. By **Phan Quý Nguyên
  ([NguyenPhan2810](https://github.com/NguyenPhan2810))**, pull request #136.
- `zig/patches/0054-keyed-draft.patch` (`TF_DS_T26_KEYED_DRAFT=1`, off) and `0055-device-draw.patch`
  (`TF_DS_T27_DEVICE_DRAW=1`, off): the drafter takes the sampler's keyed Gumbel noise, and a sampled round draws
  on the device instead of copying the logits to the host. Both are opt-in; unset, the engine is bit-identical.
  On the author's engine line sampled prose rose 4.6% at temperature 0.7 and 7.2% at 1.0 (`0054`), and sampled
  code 2.4% and prose 1.6% (`0055`); neither is measured on this recipe's image. `0052-prefill-slice.patch` and
  `0053-expert-prune-cap.patch` come with them as the prerequisites their diffs were generated on: both are off
  by default, and `0053` is **lossy** if `TF_DS_T13_EXPERT_PRUNE` / `_CAP` are set, so leave those unset. By
  **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, pull requests #107-#110.
- `start.sh` warns when `GRAPHS=1` and the pool (`POOL`, else `CONTEXT`) is not a multiple of 4096. A round's context
  bucket is capped at the pool (`round.zig` `bucketFor`), and an off-grid cap gives the indexer an `_index_score` tile
  count the kit has no captured variant for: at `CONTEXT=400000` a prompt past 262,144 positions failed with
  `MissingTritonVariant` and later requests with `CudaFailed (901)` (issues #65, #63; 524,288 and 1,048,576 did not).
  The engine side (ending a failed capture on the side stream too) is still open in #65. Test in
  `scripts/test_scripts.py`. Reported by **Cristiano Revil ([cristianorevil](https://github.com/cristianorevil))** and
  **XueYun ([xueyuenet](https://github.com/xueyuenet))**, with the window data from **ldenaeyer**.
- `zig/patches/0059-lane-thread-binds-context.patch` (always on): the lane host's thread makes its CUDA context
  current as it starts. With the spill tier on, the first request after a start that resumed a state from disk
  reached the tier's restore (through the prompt cache, whose calls are not wrapped) before any backend call had bound
  the context on that thread: the restore failed with `CUDA_ERROR_INVALID_CONTEXT` and the request prefilled from 0.
  Host test: `lane_host_tier_test.zig` (fails without the change). Not yet run on a pair. Reported with the
  diagnosis by **Phan Quý Nguyên ([NguyenPhan2810](https://github.com/NguyenPhan2810))**, issue #102.
- `zig/patches/0058-responses-include-encrypted.patch` (always on): `/v1/responses` accepts and ignores
  `include: ["reasoning.encrypted_content"]`, which Pi and other Responses-API clients send with every reasoning
  request; before, each such request was refused with a 400. Other `include` values are still refused. Test:
  `zig/src/server/responses_include_test.zig` (fails without the change). Reported by **Unitea
  ([unitea1992](https://github.com/unitea1992))**, issue #99.
- `zig/patches/0057-drop-reasoning-history.patch` (`DROP_REASONING_HISTORY=1`, off by default): rank 0's
  `--drop-reasoning-history` removes `reasoning_content` from every assistant turn before the chat template renders, for
  clients that replay each turn's reasoning in a tool loop (long agent runs drifted into flat, then repeating reasoning:
  3 of 6 replayed replies looped without it, 0 of 6 with it). With it on, each turn re-prefills the previous reply.
  `start.sh` accepts only `0`/`1`. Sent as `0049`; renumbered (0049-0051 are Lukasz Raczylo's). By **marknx
  ([marknx](https://github.com/marknx))**, [pull request #116](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/116).
- `start.sh`'s Engram pre-flight (`port_engram_check`, issue #61) lists a folder the way the engine's rank fingerprint
  now does: every entry but a directory, dotfiles included, its size read through symlinks (rebased `0016`,
  `rank_identity.zig`'s `listing()` stats through links since the move to `fbbc971`). It still skipped symlinks, so with
  `SPILL_GIB` on and `HEAD_ENGRAM_DIR` empty it refused a start the engine accepts: rank 0's HF snapshot listed nothing
  against the worker's copied files. `HEAD_ENGRAM_DIR` is now optional (local Engram reads); folders that really differ
  are still refused before anything is stopped. `scripts/port_test.sh` covers a symlinked snapshot, a directory in it and
  a dotfile. Reported by **Kyungtaek Lee ([lastingchild](https://github.com/lastingchild))**.
- `zig/patches/0040-restore-room.patch` (on with `SPILL_GIB` or `KV_SHARD=1`, no switch): a disk restore or a memory
  resume that the KV pool has no room for while other streams run now gets its room the way a prompt pass does, instead
  of the prompt running from 0. A restore refused with `ContextFull` goes back to the queue's front and asks again, for
  `TF_SPILL_LOAD_WAIT_MS` (30 s) at most, then takes what memory holds as before; `/metrics` counts
  `prompt_cache_restores_room_waits` and `prompt_cache_restores_room_wait_expired`. With `KV_SHARD=1` a restore whose
  part no eviction frees moves one live stream to the other part first, and, with carries on (the default), a hit its
  part cannot keep resumes in place (the kept states over its tail give their room, one live stream moves, or it waits
  up to 10 s) instead of being dropped. While it waits, the request holds the queue as a waiting prompt pass does.
  Before it, one conversation of about 600K tokens ran from 0 fourteen times in 36 hours on a pair (4 restores, 10
  hits). Host tests in `lane_host_robust_test.zig` (each also with the prompt pass in pieces and cut-ins),
  `kv_lanes.zig` and `parts.zig` ("11 room", three mutants). By **[nuk3s](https://github.com/nuk3s)**.
- `zig/patches/0041-service-between-pieces.patch` (always on): with the spill tier on (`SPILL_GIB`) and `TF_FILL_CHUNKS`
  set, the run loop asked for the service of parked work (restores, staged writes, deferred retries) on every loop while
  a prompt pass waited for its next piece, and the service fence (`0020`) refused it each time: `tensorfold:service_refused`
  went up, the log called it "an engine bug" once, a debug build panicked, and parked work moved only inside a piece. The
  run loop now services it between two pieces, as `Stream.between` does inside one. Nothing changes without
  `TF_FILL_CHUNKS`, with `SPILL_GIB=0` or with `KV_SHARD=1`. A host test that panics without the fix.
  By **[nuk3s](https://github.com/nuk3s)**.
- `zig/patches/0047-replayed-reasoning.patch` (always on): an assistant message's `reasoning` field reaches the chat
  template as its `reasoning_content`, as vLLM's `chat_utils` reads it. The engine read only `reasoning_content`, and
  LiteLLM's `hosted_vllm` provider (1.103.4) removes that field from assistant messages and keeps `reasoning`, so a
  client behind it lost all of its replayed thinking and every history turn rendered as `<think></think>` and the
  answer. In one 22-turn tool session that grows from 0.6K to 171K tokens (temperature 0, on a pair), the next reply
  thought at 22 of 22 points with the reasoning in history and at 6 of 22 without it (0 of 9 above 100K). A client's own
  `reasoning_content` wins; a request without an assistant `reasoning` field renders byte for byte as before. Two host
  tests in `messages.zig` fail without the change. By **[nuk3s](https://github.com/nuk3s)**.
- `zig/patches/0048-stream-tool-calls.patch` (always on): DeepSeek-V4.1's DSML tool calls stream as they decode. The
  engine sent each call whole when the reply ended, so a client saw nothing while the model wrote it: on a pair, a Write
  call's 869 characters of arguments came through LiteLLM's `/v1/messages` as one `input_json_delta` after 4.1 s without
  an event. Now a call's header goes out when its invoke name is whole, string values go out as JSON-escaped pieces while
  they decode, and other values when their parameter closes. The pieces join to the parsed arguments byte for byte, and
  the finish checks what went out against the parse and sends nothing twice. On a pair with the patch, a Write call with
  1,014 characters of arguments streamed as 47 argument deltas on the chat route and 48 `input_json_delta` on
  `/v1/messages` (1 and 1 on the image before it), and as 46 through LiteLLM's `/v1/messages`. Requests without tools,
  whole replies and `parallel_tool_calls: false` are unchanged. Route tests with real DeepSeek-V4.1 token sequences (10 of
  14 fail without the patch), a golden stream and a fuzz test of 14,000 replies. By **[nuk3s](https://github.com/nuk3s)**.
- `zig/patches/0051-prompt-rows.patch` (`TF_DS_PROMPT_WINDOW_ROWS`, `TF_DS_PROMPT_GEMM_ROWS`; unset: the engine unchanged): two switches choose the kernels a short prompt chunk takes. On a GB10 pair `TF_DS_PROMPT_WINDOW_ROWS=128` took about 40 ms off the first token of prompts of 64 to 127 tokens (greedy replies unchanged, the author's engine line). By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #106](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/106).
- `zig/patches/0050-draft-calibration.patch` (`TF_DS_T25_DRAFT_CAL=w`, off unless set): each stream calibrates its draft survival by the acceptance its verifies realise, so a stream whose text accepts fewer drafts than the prior expects is granted fewer, and one that accepts more is granted more. On a GB10 pair with `w=0.05`, greedy prose went from 79.7 to 85.4 tok/s and code stayed at 115.9 (the author's engine line, same hardware and model), and replies were unchanged. `TF_DS_T25_CAL_LOG=n` prints every n-th calibrated verify. By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #105](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/105).
- `zig/patches/0049-first-draft-depth.patch` (always on): a stream's first drafts after its prompt take the head's depth, as every later round does. The learned-cost rule priced them from the load-time table before any round was measured, so the first request after boot drafted 3 where the same request warm drafted 5, and its greedy reply could differ from the warm reply. On a GB10 pair the first greedy reply after boot matched the warm one for all 8 prompts of a fixed set at six consecutive builds after the fix, and for 7 of 8 before it. By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #104](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/104).
- `zig/patches/0056-server-picture-prepare-scratch.patch` (always on): `spans()` (`zig/src/server/prompt.zig`) prepared every picture
  of a request in the request's arena, whose frees reclaim almost nothing, so a 1024x650 screenshot kept ~16 MiB until the request ended,
  for every picture on every turn (the cached prefix's pictures are prepared again for their digests). A scratch arena on the
  server's allocator now holds one picture's preparation at a time and only the payload is copied out; a refusal's message is
  copied out first. On a pair, a cold request with 30 screenshots took the head's `MemAvailable` 0.23 GiB under its level
  just before, against 0.71 GiB without the patch (~16 MiB a picture).
  By **marknx ([marknx](https://github.com/marknx))**, [pull request #112](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/112).
- `zig/patches/0046-server-get-delete-body-discard.patch` (always on): a `GET` or `DELETE` that carries a request body has
  it read and dropped before its route. The dispatch read no body on either method, so the bytes stayed in the socket and
  the next request on that connection was parsed from them: on the image before this patch, a `GET /models` after a
  body-carrying one answered `501 Unsupported method ('probe=0044&scanner=1GET')`. By **Christopher A. Williamson
  ([cawilliamson](https://github.com/cawilliamson))**, [pull request #37](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/37)
  of the 4-Spark recipe, where it is `0044`; carried as sent. `tools/claims/0046-server-get-delete-body-discard.sh`, written
  by **Hector Isaza ([hecisaza](https://github.com/hecisaza))** with the verify step of
  [inference-agent-kit](https://github.com/hecisaza/inference-agent-kit), checks it on a running server: on a pair it exits 1 on
  the image before the patch and 0 on `exl3-tp2-9d0f4a04af7f`, whose replies to `tools/exact.py`'s 39 prompts are identical
  ([measurements](docs/measurements.md)).
- `zig/patches/0042-kv-shard-pieces.patch` (no switch of its own): with `KV_SHARD=1` a prompt pass runs in pieces, so
  `TF_FILL_CHUNKS`, `TF_FILL_CUT_IN` and the rest work with KV sharding. Before, `Lanes.prefillPart` ran every sharded
  pass whole: a short request waited for a cold long prompt (25.7 s for one sent 8 s into a 70K-token prompt; 0.37-0.5 s
  with `0042` and `TF_FILL_CHUNKS=1 TF_FILL_CUT_IN=8192`, the long reply's tokens unchanged), and
  `TF_FILL_CHUNKS` still turned `0005`'s interleave off. A pass keeps its extent and part between its pieces; its
  borrowed twins are pinned only while a chunk runs, so a placement between two pieces may give them back (the pass
  then fetches). A pass a short prompt cut into binds its twins again as it resumes, on rank 0 and on the follower at
  the `fill_resume` frame: before, the planner's fill stayed the cut-in's, and the cut-in's first decode round would
  have re-made the view at the cut-in's extent on the paused pass's slot. Without `TF_FILL_*` nothing changes. By
  **Robert Wojciechowski ([wojo](https://github.com/wojo) on GitHub, [@rwojo](https://x.com/rwojo) on X)**.
- `zig/patches/0043-picture-resume-skip.patch` (always on, issue #90): a prompt pass that resumes a kept state no longer runs
  the vision tower for, or sends rank 1 the rows of, the pictures wholly before the kept state's end. Since the pin
  moved to `fbbc971`, every turn of a conversation that carries pictures re-ran the tower on all of them and sent all
  their rows across, ~5.5 s per request on a pair regardless of the prompt's length, although those rows are never read
  (embedding, image routing and the Engram mask only touch the spans that overlap the chunk being computed). `0021`
  skipped them on the `629c524` pin (`pictureNeedsRows`); the rebase onto `fbbc971` kept the helper and its test but
  lost the call in `fillOpen`, which this restores. Pictures that straddle the resume point, and passes that do not
  resume, are handled as before.
  By **Dick Lai ([laidick](https://github.com/laidick))**, [pull request #93](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/93).
- `zig/patches/0045-cut-in-tail.patch` (with `TF_FILL_CUT_IN`): a queued prompt cuts in between another pass's pieces when the tokens
  it computes past the kept state it resumes fit `TF_FILL_CUT_IN`, not its whole length; a turn of a 300K-token conversation with 1.5K
  new tokens now cuts in. A prompt with pictures cuts in when every picture is inside that kept state (no tower run, no rows: the
  `pictureNeedsRows` test). Unchanged: one cut-in at a time, none into a pass with pictures, and a prompt that needs picture rows waits.
  The bound stays hard: if the kept state is gone when the pass opens (stale, or no room to move it), dsv41's `fillOpen` refuses the
  cut-in (`error.FillBusy`) before anything changes, and it waits for the pass in pieces as a long prompt does (it used to be dropped).
  By **Dick Lai ([laidick](https://github.com/laidick))**, [pull request #95](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/95).
- README: the front page keeps the performance tables, requirements, quick start and the main settings (246 lines, was 595); the rest moved,
  unchanged except where it was out of date, to `docs/`: `requirements.md`, `how-it-works.md`, `configuration.md`, `memory-and-safety.md`,
  `spill-and-kv-sharding.md`, `abliterated.md` and `measurements.md` (which now records the 29 October 2026 checks on the current image).
- `zig/patches/0035-engram-lead-failure-paths.patch` (always on): Engram prompt reads fail safely with
  `TF_DS_ENGRAM_LEAD` and without it. A read that fails on one rank only (a disk or memory fault) left that rank out of
  the layer's collective while the other waited in it; it now ends the pair (`EngramRankFault`, status 75 for the
  supervisor to restart both ranks). A table shorter than the hasher's row range is refused at start, the follower
  joins its Engram readers on every exit, an AIO allocation failure records no batch, and `Model.open`, `Pool.init` and
  `Tables.open` release what they made on failure. A read failure on both ranks now restarts the pair too, instead of
  failing one request. By **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- The engine pin moves to `fbbc971` (BertholomusAI's `deepseek-v41-zig` tip of 2026-10-23, was `629c524`), with the
  series rebased onto it: `0002` and `0006` are gone (the engine's `TF_DS_ENGRAM_LEAD` and `3de79d8` do their jobs),
  twelve patches are adapted to the engine's prompt pass in pieces (`TF_FILL_CHUNKS`, `TF_FILL_CUT_IN`; `start.sh` passes
  `TF_FILL_*`), and `0034` holds two follow-ups. Details in `zig/patches/README.md`. By **eleata**.
  Three behaviour changes come with the pin even with every switch off: a DSML call to a tool the request did not
  offer is now returned as a `tool_calls` entry under the model's own name (`tool_parse.zig`, as #67 asks), so a client
  that runs call names without checking them against its own tool list should check them; the prompt cache's `tail`
  rule passes over a kept state within the window's rows of the prompt's end (`prompt_cache.zig` `find`); and prompts
  with pictures keep and resume states by default, keyed by the pictures' SHA-256 digests (`TF_DS_IMAGE_CACHE=0` turns
  it off). Also from the engine: a malformed `TF_FILL_*` value is ignored silently (the pass then runs whole), and
  `TF_DS_SOLO_OVERHEAD` / `TF_DS_NO_COPIES` count as on for any set value other than `0`, an empty one included.
- `zig/patches/0038-aligned-index-views.patch` (always on): the prompt pass's indexer scores rows in blocks, and a block
  size that was not a multiple of 16 (137,612 compressed keys gave 121-row blocks) put a later block's views off the
  16-byte boundary the kit's kernels were captured for: no matching variant, `MissingTritonVariant`. Blocks are now a
  multiple of 16 rows (a row's scores are its own: no bits change), and a replay cut with an odd first row copies the
  positions to an aligned buffer. From the 4x recipe's `0005` and `0007` (Mia's AI Lab), carried onto the `fbbc971` pin;
  a host test for the block size. It may be related to #65 and #36, but that is not shown.
- `zig/patches/0037-rendezvous-ports-early.patch` (on): rank 0 opens its follower's port before its weights load and takes
  the connection afterwards. It used to listen only after its own weights had loaded, while the worker retried its
  connect for a fixed 300 s, so a worker that finished loading more than 300 s before the head (the head reading its
  weights cold, say) exited with `ConnectFailed`; now it waits in the port's backlog. `TF_DS_CONNECT_S` (default 300)
  sets that retry window on both ranks; `start.sh` refuses a value that is not 1 to 86400. Host tests: a peer that
  connects before the accept (also through `Fan`) is linked once rank 0 takes its port, and the setting's parsing; a
  `scripts/port_test.sh` check that it reaches both ranks. After the 4x recipe's `0035` (Mia's AI Lab), which found it
  there (its issue #3, diagnosed by shanedertrain).
- `zig/patches/0036-metrics-cached-prompt-tokens.patch` (always on, issue #58): `/metrics` publishes
  `prompt_tokens_cached_total`, the prompt tokens of finished requests restored from kept prompt states (they are in
  `prompt_tokens_total` too), repeated under vLLM's `prefix_cache_hits_total` / `prefix_cache_queries_total`; `/health`
  carries `prompt_tokens_total`, `cached_tokens_total` (the name sparkDash reads) and `generation_tokens_total`, read
  together with the `/metrics` counters so a scraper never subtracts a cached count from another moment's prompt count;
  `/v1/models` names `max_model_len` (the context window; sparkDash's Context tile reads it). Computed prompt tokens
  are `prompt_tokens_total - cached_tokens_total`. Counters are left out for an engine that keeps no prompt states. The
  counter and its vLLM names are by **manuel1618 ([manuel1618](https://github.com/manuel1618))**
  ([pull request #8](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/8) of the 4x recipe, a backport of the TensorFold commit `ce0d9053` by juliankang4), adapted here with
  `/health` and `/v1/models` added; host tests in `zig/src/server/status_totals_test.zig` and `metrics.zig`.
- `./stop.sh` exits 1 when a rank could not be stopped or a Spark's containers could not be listed (ssh or `docker ps`
  failed), and says which Spark it left alone. Before, such a Spark counted as having no container, stop.sh exited 0,
  and `./start.sh restart` went on to launch a rank while the old one might still hold the GPU's memory. The prepared
  marker (`scripts/config.sh`, `prepared_state`) now covers the chat template's sha256, `HF_CACHE`, `NFS_PATH`,
  `NFS_VOLUME` and each `NFS_SERVER`, quotes every field, is swapped in whole, and a state that cannot be computed
  (the template cannot be hashed) stops `start.sh` instead of comparing equal to a missing marker, which read as "ready".
  The marker's text changes: the next `./start.sh` on a running pair asks for one `./start.sh restart`. By **[SvangenStudios](https://github.com/SvangenStudios)**
  ([pull request #4](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/4) of the 4x recipe), adapted to two ranks; offline tests `scripts/test_scripts.py`
  (fake `ssh` and `docker`, no Spark): 22 of 26 fail on the previous scripts.
- `tools/validate.py` passes a check only on a real completion: an HTTP error, an `error` object, a reply that is not
  the assistant's, a tool call without an id, a function name or JSON-object arguments, and a short, empty or non-list
  `--compare` reference now fail with a message instead of passing or crashing, and an option without a value stops with
  one. By **[SvangenStudios](https://github.com/SvangenStudios)** ([pull request #5](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/5) of the 4x recipe, without its `TF_DEBUG_PROMPT_FILE` option);
  offline tests `tools/test_validate.py` (a mock server, 28 tests; 31 checks fail on the previous script).
- `zig/patches/0030-anthropic-context-management-lenient.patch` (always on): the Anthropic frontend accepts any
  `clear_thinking_<date>` edit in `context_management` with any `keep`. It accepted only `clear_thinking_20251015` with
  `keep: "all"`, so a client that clears earlier thinking when the user sends a message mid-conversation (the original
  `clear_thinking_20250929` with `keep: "none"`, which the cloud API takes) got a non-retryable 400. Other edit types are
  still refused. By **Maciej Kowalik ([koniaik](https://github.com/koniaik))**, [pull request #71](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/71); a host test in `late_system_test.zig`.
- `zig/patches/0031-anthropic-system-anywhere.patch` (always on): a `system` turn inside `messages` is accepted anywhere,
  as on the cloud API. It had to follow a user or system turn and precede an assistant turn or the end, so a client that
  injects a reminder before the newest user turn got a 400; turn-scoped `clear_at` and per-message `output_config` are
  still refused. By **Maciej Kowalik ([koniaik](https://github.com/koniaik))**, [pull request #72](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/72); the placement assertion in `late_system_test.zig` now
  expects the new behaviour.
- `zig/patches/0032-stream-keepalive-ping.patch` (always on): while a streaming reply waits for the engine and nothing has
  been sent for 25 s, it sends a keep-alive (`event: ping` on Messages, a `: ping` comment on the OpenAI frontends), so a
  proxy that closes an idle stream at about 126 s no longer cuts a long cold prefill. Replies are unchanged; a warm
  prompt sends no ping. By **Maciej Kowalik ([koniaik](https://github.com/koniaik))**, [pull request #76](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/76), measured on a pair behind such a proxy.
- `zig/patches/0033-graph-cap.patch` (on, `GRAPH_CAP=128`): the CUDA graph cache keeps at most `GRAPH_CAP` captured
  stretches a rank and destroys the least recently replayed one past it (issue #69). Before, every graph stayed until
  the process ended, so both ranks' device and host memory grew for days with growing conversations until memguard
  killed rank 0. Replies are unchanged (`tools/exact.py` 31/31 with an eviction almost every stretch) and decode at the
  default equals uncapped graphs; `GRAPH_CAP=0` keeps the old behavior. `scripts/port_test.sh` checks that both ranks
  get the setting. By **E-Zou Shen ([ezoushen](https://github.com/ezoushen))**, [pull request #70](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/70);
  renumbered 0031 to 0033.
- `start.sh` compares the two ranks' Engram folders before anything is stopped when the spill tier is on
  (`port_engram_check`, `scripts/port.sh`). The engine's rank fingerprint covers the folder's regular files by name and
  size (`zig/patches/0016`, `fingerprint.zig`'s `listing()`), and a Hugging Face snapshot holds symlinks into `blobs/`:
  with the default empty `HEAD_ENGRAM_DIR` rank 0 listed nothing against the worker's four files, so the pair refused
  to load with `FingerprintMismatch` in `engram` — after the running server had already been stopped (issue #61). The
  check refuses before the stop, naming both listings and the fix (`HEAD_ENGRAM_DIR` on a local folder holding the same
  files, hardlinked: no extra disk, and rank 0 then reads Engram locally); it stays silent while a folder is not there
  yet, warns when the worker cannot be reached, and does nothing with the tier off (KV sharding alone marks `engram`
  `shard-only`, `0018`). `scripts/port_test.sh` covers the listing, the refusal and its message, both silent paths and
  the warning. By **Qingchen Yu ([markyu0401](https://github.com/markyu0401))**,
  [pull request #64](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/64).
- `ABLIT=1` on a read-only Hugging Face blob cache: `prepare.sh` gives the overlay's work folder its own writable copy of
  the checkpoint index (the shards stay hard links), so the graft no longer fails with `PermissionError` when it rewrites
  the index (issue #42, reported by unitea1992). By **Robert Wojciechowski ([wojo](https://github.com/wojo) on GitHub,
  [@rwojo](https://x.com/rwojo) on X)**, [pull request #45](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/45);
  regression test `scripts/test_ablit_index_writable.sh`.
- Each rank's container log rotates (`LOG_MAX_SIZE`, default `100m`, and `LOG_MAX_FILE`, 3; `LOG_MAX_SIZE=` leaves the
  docker daemon's settings): the engine writes an access line for every response, so a 1 s monitoring poll grew rank 0's
  log by ~265k lines a day for as long as it ran (issue #49, reported by eleata). Checked by the `start.sh` dry-run
  golden test (`scripts/port_test.sh`).
- README: what one stream reserves out of the pool at admission (`prompt + max_tokens + ROUND_ROWS + 2`, aligned to
  2,048), with a measurement of four concurrent 500,601-token prompts in a 2,097,152-position pool. By **Maciej Kowalik
  ([koniaik](https://github.com/koniaik))**, [pull request #56](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/56).
- `zig/patches/0029-anthropic-budget-default.patch` (always on): the Anthropic frontend accepts `thinking: {"type":
  "enabled"}` without `budget_tokens`; such a request gets the server's `--thinking-budget` default, as an OpenAI-format
  request without `thinking_budget` already does (stock refused it: `thinking.budget_tokens must be positive and less than
  max_tokens`). A `budget_tokens` that is sent is checked and passed on as before (zero, negative, not an integer or not
  below `max_tokens` is still refused). By **Maciej Kowalik ([koniaik](https://github.com/koniaik))**, [pull request #53](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/53) (sent as `0014`; the refusal of a `budget_tokens` that is sent but invalid kept when ported).
- `zig/patches/0028-plain-request-text.patch` (always on): a request's own text never becomes a control token (issue #21).
  The server renders the chat template to text and encodes it with the added vocabulary, so a control token's spelling
  in request text came back as the token: a tool result holding `<｜User｜>`, a DSML call or `</think>` gave the model a
  role marker, a call or the end of its thinking. Every string of the request's messages and tools now gets the
  tokenizer's plain mark inside each such spelling before rendering (`Tokenizer.maskAdded`, `messages.maskControls`), and
  the encoder drops the mark before the pre-tokenizer. Measured through `/tokenize` on a pair: four prompts whose tool
  result spells role markers, think tags, a DSML call or the sequence tokens held 30-34 control ids before, 28 after
  (the template's own); three clean conversations (plain, Unicode, JSON) give identical ids; reply ids unchanged
  (greedy, seeded temperature 1, thinking, a tool call, a 10K-token prompt); `tools/validate.py` passes (video aside).
  The output side (`reply_text.splitThinking` reads `</think>` from text) is not changed. The Anthropic `count_tokens` route masks the same way (added when ported). By **[Coinupbtc](https://github.com/Coinupbtc)**, [pull request #43](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/43) (sent as `0013`).
- `zig/patches/0027-tool-call-prose.patch` (always on): the text a reply writes before its tool calls is the reply's
  content, without the two newlines that start the calls, as the checkpoint's reference parser reads it
  (`encoding/encoding.py`, `parse_message_from_completion_text`: the calls start at `\n\n<｜DSML｜ calls`; `render_message`
  writes `content + "\n\n" + calls` back). A reply without streaming used to return `"content": null` whenever it made
  calls, so the client never saw the text (in one case a 3,671-character plan) and sent the turn back without it. A
  streamed reply sent the two newlines as content, so a client that keeps the content as it arrived sent back
  `text\n\n\n\n<｜DSML｜ calls>`. Measured on a pair: three long tool-calling replies (thinking high, 780-4,757 characters of
  reasoning, 2,369-3,645 of text) sent back as they streamed now give the next prompt exactly the generated tokens (3 of 3;
  before: 0 of 3, each diverging right before the calls), and the non-streamed reply's turn sent back as returned does
  too. Reply ids are unchanged (greedy, seeded temperature 1, thinking, a tool call, a 10K-token prompt). A streamed
  paragraph break now waits for the next token before it is sent. By **[Coinupbtc](https://github.com/Coinupbtc)**, [pull request #44](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/44) (sent as `0012`).
- **Rank 0's memory with long prompts:** `zig/patches/0023-server-prepare-memory.patch`, a fix to the base engine after
  the port's series (also offered alone as its own pull request). A prompt's render and tokenization kept their scratch
  in the request's memory until the reply ended: a resumed ~948K-token conversation held ~1.3-1.5 GB on rank 0, and
  eight at once took its MemAvailable from 6 GiB to 0.16 GiB until the memory guard killed it. The tokenizer and the
  template give their scratch back, a prepare waits while others are in flight and MemAvailable would fall under
  `TENSORFOLD_PREPARE_FLOOR_GIB` (default 3; `0` off), and a kept-alive connection keeps at most 1 MiB between its
  requests. Replies are unchanged (`zig build test-golden`). By **Robert Wojciechowski ([wojo](https://github.com/wojo) on GitHub, [@rwojo](https://x.com/rwojo) on X)**.
- **Port of Robert Wojciechowski's (**[wojo](https://github.com/wojo)** on GitHub, **[@rwojo](https://x.com/rwojo)** on X) GLM-5.3-Flash patches, off by default**
  ([docs/PORT-RECIPE.md](docs/PORT-RECIPE.md), README "Spill v2 and KV sharding"): the spill tier and its v2 block store
  with quotas and crash recovery (GLM `0088`/`0110`, PRs #78 and #124, on **[BadAd84](https://github.com/BadAd84)**'s
  block-tier design, #118), chat continuation (`0111`, #128), KV sharding with prompt borrowing and the ring exchange
  (`0118`, #152) and the parked-page startup budget (`0119`, #149), ported to the native engine as twelve
  patches, `zig/patches/0011` to `0022`, one per feature with a header in the GLM recipe's style (each checked with
  `git apply --check` on a clean `TF_REF` after `0001`-`0010` and the ones before it; the new `scripts/port-patches.sh`
  exports later engine work on top). **KV sharding builds on `0008`'s pool:** one `POOL` setting; with
  `KV_SHARD=1` the same pool is cut into one part a Spark, each holding a whole window (empty `POOL`: the pool that
  needs, 2,101,248 at the 1M window), and each Spark keeps only its part's compressed KV, about half the KV memory a
  Spark for the same `POOL` (measured at 2,101,248: 1,062 MiB a rank against 1,783 MiB replicated; decode 1-4%
  slower). Settings `SPILL_GIB`, `SPILL_DIR`, `WORKER_SPILL_DIR`, `SPILL_FLOOR_GIB`, `SPILL_QUOTA_GIB`, `KV_SHARD`,
  `KV_SHARD_DECODE` and friends, mapped in one place (`scripts/port.sh`) and passed to both ranks alike; each Spark's
  own spill folder checked on both (local disk, outside the NFS export, the model folders and archives, not
  root-owned, above the floor) and mounted at `/spill`; a set setting that cannot run refuses the start. With
  everything off the only change in the docker commands is a `tf.recipe.port=off` label. Also: a broken rank pair
  ends rank 0 with status 75 instead of hanging it (`0020`; on with two ranks whatever the settings, since it acts only
  after a failure; `TF_DS_PAIR_BROKEN=degrade` opts out), for a supervisor such as the systemd service below to restart,
  and `start.sh` hands an exited container to `stop.sh`, which saves its log before it is removed; spill files are
  handed back to the folder's owner by a minimal container (only the marked folder, root-owned files and directories
  only, no symlinks, no network, `CHOWN` + `DAC_READ_SEARCH` only); `MIN_AVAIL_GIB` counts parked per-CPU pages
  (`scripts/memavail.sh`); the end-to-end tools in `tools/` read an API key only from `API_KEY` or `--api-key-file`
  and never write it to receipts; `ZIG_MIRRORS` for the compiler download. Validated on the pair:
  replies byte-identical to the stock engine in every configuration; resuming a 237k-token conversation from disk
  after a restart takes 1.7 s against 118 s recomputed. By **Robert Wojciechowski** ([wojo](https://github.com/wojo) on GitHub, [@rwojo](https://x.com/rwojo) on X), pull request
  [#30](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/30).
- The default checkpoint stays EAQ v1 (`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` @ `45ee5d0f`, 39 shards,
  ~196 GiB); the experimental EAQ v1.1 pack is opt-in with `EAQ_V1_1=1` (`...-EXL3-EAQ-v1.1-2.9-bpw` @ `aee640e2`). v1.1
  keeps EAQ v1's widths but stores 27 indexer/compressor linears as BF16, so the engine must have the mixed-pack loader.
  `ABLIT=1` works with the v1 default and is refused when v1.1 is selected. `scripts/test_checkpoint_pin.py` checks both
  pins. The recorded `tools/exact.py` token hashes are EAQ v1's; v1.1's weights differ, so record a new baseline before
  comparing replies. EAQ v1.1 support by **Mykhailo Tamarin** ([MykhailoTamarin](https://github.com/MykhailoTamarin)), pull request
  [#57](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/57) (this entry and the three below; its engine
  patches rebased after the port's series as `0024`-`0026`).
- Mixed-pack loader: `zig/patches/0024-mixed-pack.patch` and `zig/patches-inputs/0001-mixed-pack-rank-cache.patch`.
  The rank-cache planner reads the checkpoint's headers and, for a whole replicated linear stored as a BF16 `.weight`
  instead of trellis/suh/svh, plans one plain entry. The serving engine loads that entry as a plain BF16 linear and runs
  it through cuBLAS (`cublas.Blas.linearBf16`, torch's bf16 `nn.Linear`) in decode and prefill, with the exact
  bf16 -> fp32 widen where the caller wants fp32. EAQ v1.1's 27 linears are 8 `attn.wq_a`, 8 `attn.indexer.wq_b`,
  4 `attn.compressor.wkv`, 3 `attn.compressor.wgate` and 4 `attn.indexer.wk`; the load prints
  `mixed pack: 27 float linears`. An EXL3-only pack (EAQ v1) plans no plain entries and runs exactly as before, so the
  same image serves both. The patch is checked against `TF_REF`/`INPUTS_REF` by `scripts/test_mixed_pack_patch.py`. (#57)
- BF16 sources widen to the f32 entries the loaders plan: `zig/patches-inputs/0002-widen-bf16.patch` in the rank-cache
  writer, and `zig/patches/0025-widen-bf16.patch` in the engine's checkpoint reader. EAQ v1.1 (as v1) stores the eight
  `attn.indexer.weights_proj.weight` tensors as BF16 while both plans ask for f32, so the first rank-cache write stopped
  with `error: UnsupportedConversion`; the widen is exact (BF16's bits in the high half, zeros below), the loader's
  `.to(torch.float32)`. `scripts/test_mixed_pack_patch.py` checks both patches. (#57)
- A mixed pack's plain (cuBLAS) linear runs over a fixed number of rows: `zig/patches/0026-plain-rows.patch` and
  `TF_DS_PLAIN_ROWS` (default 16, never beyond a round's rows; `0` turns the padding off). cuBLAS picks its kernel and
  split-K from the GEMM's shape and its rounding follows the pick, so a decode round whose row count changes with the
  streams or the draft block could change a token's bits. On the pair, without it, drafts-on and drafts-off replies
  matched 4 of 8 `tools/validate.py` prompts, and its 8-concurrent check matched 4 of 8 with drafts off (6 of 8 with
  drafts on); with it, the saved replies matched 8 of 8, the 8-at-once check matched 8 of 8 with drafts on and off, and
  all 31 `tools/exact.py` cases were identical with drafts on vs off. The EXL3 linears are untouched: their kernels
  compute each row in a fixed order, which is why EAQ v1 kept the same bits across round shapes. (#57)

- Optional `systemd/dsv41-tensorfold.service` and `docs/systemd.md`: a manually configured user service for the existing
  foreground launcher, with `PREPARE=0`, a 60-second failure restart delay and at most three starts in 30 minutes.
  Nothing installs or enables it automatically. Unit validation and opt-in transient stub tests cover failure exits,
  the start limit, successful exit and an explicit stop. Requested by **m-naoki-m**, issue
  [#32](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/32).

- Document shared-pool residency (#20, **meleesciony**), cached versus computed prefill, and effort/budget limits for recurring reasoning-loop questions (#33, **Lcys**; #37, **koniaik**).

- Bound RDMA idle/nap settings in both the launcher and engine; reject invalid or excessively long sleeps. Added regressions fail on the original #26 parser. The idle back-off is by **MykhailoTamarin**, pull request [#26](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/26).
- Keep both ranks' pool and RoPE window consistent: raw `TF_DS_POOL` / `TF_DS_WINDOW` exports cannot override the launcher's `POOL` / `CONTEXT` mapping. A regression exercises conflicting exports against both rank settings.

- Repair the default checkpoint pin independently of #38's credential-handling changes: the removed `6d54be4f` revision returns HTTP 404, while `45ee5d0f` resolves with all 39 checkpoint shards. Reported by **ajbmachon** (#36) and **yume-arasaki** (#38). `RUN_HF_PIN_CHECK=1 python3 scripts/test_checkpoint_pin.py` checks the public Hub revision and required files; it fails on the removed pin.

- Reject `ROUND_ROWS` above 16 before starting: the pinned kit has no `_rowmm_parts` specialization above 16, so larger configured rounds could fail with `CudaFailed` (issue [#23](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/23), reported by **Nollio**). CPU regression tests cover the unsupported settings; wider kernels remain under review in #31.

- Check the worker's model/kit/token-map file view before stopping or launching ranks, including cached preparation; reject directories as required files. By **aoeu10**, pull request [#25](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/25), with CPU regression coverage.

- Worker cache cleanup handles login shells that reject unmatched globs; regression tests cover an empty cache and stale-file cleanup. By **mvandergrift**, pull request [#19](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/19).

- `tools/bench.py` uses the port the server actually listens on when neither `--url` nor `API_URL` is given: `PORT` from the
  environment, then from `scripts/local.sh` (the file the README says to put settings in), then the recipe's 8888. A pair that
  moved `PORT` no longer gets a page of `Connection refused` from the recipe's own bench. `--url`, `API_URL` and `PORT` keep
  their precedence. By **yume-arasaki**, pull request [#39](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/39); regression coverage also checks repeated assignments and avoids evaluating shell text.
- `zig/patches/0008-pool-window.patch` and `POOL` (empty: `CONTEXT`, as before): the shared pool may be larger than the window. A kept prompt holds its extent, so at the default 1,048,576
  positions three 386K-token conversations cannot all stay resident (issue [#16](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/16) is the picture case of the same
  placement). The RoPE tables are sized by the window now, not the pool (the kit's tables already hold 1,114,112 rows). The extra KV is host memory: about 0.9 GiB a rank per 1,048,576 positions
  (`POOL=2097152`: head idle `MemAvailable` 6.76 to 5.71 GiB, lowest during a cold 96K-token prompt 5.89 to 4.49 GiB; worker 8.63 to 7.43 and 8.60 to 7.33). The patch applies on its own. By **ezoushen**, pull request [#10](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/10).
- `zig/patches/0001` (the prefill indexer split between the two ranks) runs by default in prompt chunks that end at 65,536
  compressed keys or more (token 131,072), where the indexer's work outgrows the all-gather of its selections; below that the
  replicated loop runs as before. Cold prefill against the image without it (three alternating pairs, both images built on the
  head): +4.25% at 256K and +7.46% at 400K; 8K/32K prefill, decode and four streams within 0.9%. Replies keep their bits.
  `TF_DS_IDX_SPLIT=1` splits every eligible chunk as before, any other value turns it off. By **aaa4xu**, pull request [#35](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/35).

- `zig/patches/0010-rdma-idle-nap.patch` and `RDMA_IDLE_S` / `RDMA_NAP_US` (on by default; recipe 2 s quiet, 500 µs
  nap; the patch's engine fallback is 100 µs): the RDMA gather's proxy naps once the engine is idle instead of spinning a
  core on each rank (the logic of [TensorFold PR #27](https://github.com/bertholomus/TensorFold/pull/27), ported to the
  Zig ring). A decode round's gathers come microseconds apart, so they never see a nap; the first gather after a quiet
  spell waits at most one nap (0.5 ms at 500 µs). `RDMA_IDLE_S=0` keeps the stock always-spinning proxy for an A/B. The
  patch applies after 0001, 0002 and 0004-0006; `zig fmt --check` and `zig ast-check` pass. Measured on this pair with
  `RDMA_NAP_US=100`: the proxy thread used 11.2% (rank 0) and 8.8% (rank 1) over a 20 s window with the lane host idle,
  against ~100% a rank before. The Zig ring's two CQ polls per wake cost more than PR #27's Python line (3.9-5.2% at
  100 µs), so the recipe sets 500 µs; the wake rate falls 5x and the proxy should sit near 2% a rank. 2 s is enough that
  active decode never naps.
- `prepare.sh`'s "cannot mount ... over NFS" error shows the last four lines of docker's output, not only the last (which was always
  docker's "Run 'docker run --help'" line, never the reason); the README's NFS section says what to check (issue
  [#15](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/15), reported by **aoeu10**). The README's memory note now
  records the 464K-token head kill at `CONTEXT=655360` and keeps the 512K guidance (issue
  [#17](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/17), reported by **tanchunsiong**).
- `ABLIT=1`: the drafter drafts again (**sunlinhua-dotcom**, issue [#11](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/11) and
  [pull request #12](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/12); the same finding, with a second measurement
  on stock-vs-grafted decode, was reported by **Ye1806431561** in issue [#13](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/13)
  and pull request [#14](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/14), which relinks the unedited shards to stock instead;
  #12 is the one taken). The overlay's `apply_mia29_wo_b_graft.py` casts four MTP tensors from F16 to F32 for another
  engine; this one uploads `mtp.2.confidence_head.proj.weight` as stored and reads it as F16 (`draft.zig`), so from the F32 copy the
  confidence head computed garbage and the engine drafted 0.2-0.8 tokens a round while acceptance stayed high. `scripts/ablit_stock_dtypes.py`
  (prepare.sh, after the overlay, and once on a checkpoint prepared before) gives the four tensors stock's F16 bytes back after checking that
  each is a pure cast (`scripts/test_ablit_stock_dtypes.py`, run in the image, covers the give-back, the untouched hardlinked stock shard, the second run and the refusal); every other tensor, the 104 overlay tensors included, is left as it is, and the checkpoint's headers then match stock's.
  A checkpoint prepared before this rebuilds both ~106 GB weight files on the next start. **Measured on the pair** (the same F16 bytes written
  into both ranks' weight files in place; after and stock back to back, same script): ABLIT decode is back at stock's speed, default sampling
  50.8 -> 68.6 tok/s (stock 69.1, 99%), code 60.8 -> 114.8 (stock 110.8), prose 52.5 -> 70.7 (stock 75.1), structured 48.7 -> 142.1 (stock 137.8),
  single stream; 4 streams prose 104 -> 134.9 (131.0), code 112 -> 157.4 (155.6); acceptance equal to stock's.
  The script was run on copies of the real shards 38 and 39: four tensors given back, equal to stock's bytes, the other 9,788 equal to the
  overlay's, the originals untouched, a second run writes nothing; a tensor that is not a pure cast is refused (exit 1).
- `start.sh` re-reads the memory available on both Sparks for up to `MIN_AVAIL_WAIT_S` seconds (default 30; 0 reads once) before it
  refuses a start under `MIN_AVAIL_GIB`. Right after an image build or a large copy the page cache is counted as available only as it
  is written back: 111.1 to 111.6 GiB was read on a worker a few seconds after a build, 119 GiB once it settled, and the 112 GiB check
  refused a start the Spark could take. The README's `MIN_AVAIL_GIB` default reads 112, as `scripts/config.sh` has it (it said 109).
  By **ezoushen**, [pull request #7](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/7).
- `THINKING_BUDGET` (empty by default): passes `--thinking-budget` to rank 0's `tensorfold-native serve`, so a turn that would spend its whole `MAX_TOKENS` thinking
  has its think block closed after that many reasoning tokens and the answer continues (a request's own `thinking_budget` wins). Checked on the pair: a budget of 1,500
  gave about 1.5K reasoning tokens and a finished answer. README: the engine refuses a `top_k` above 56 (`TooManyCandidates`) and `top_k` 0 or -1.
  By **ezoushen**, [pull request #8](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/8).

- Issues #3 and #2 in the engine (patches, both **off or on as noted, not yet merged**): `zig/patches/0005-prefill-interleave.patch` (**Coinupbtc**,
  [pull request #5](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/5)) gives the streams already live decode rounds and their cancels between the
  chunks of a long prompt pass, `PREFILL_INTERLEAVE_MS` (default 0: off); `0006-image-prompt-cache.patch` lets a prompt with pictures resume and keep prompt states,
  keyed by the pictures' content (on; `TF_DS_IMAGE_CACHE=0` turns it off). The patches apply in order on the pin, and the engine's host tests pass with all five (21/21 steps).
  **Measured on the pair** (2026-10-19, image `exl3-tp2-8eb5919ff0a4`, interleave 250 ms): a 120K-token cold prompt no longer freezes a decoding stream (longest gap 1.3 s, was
  90 s; the prompt takes 99 s, was 91 s) and a cancel is answered 0.74 s after the client leaves, inside the other prompt's pass; a conversation with a picture resumes
  26,624 of 27,142 tokens on turn 2 (0.8 s, cold 14 s) and another picture with the same text stays cold; `tools/exact.py`: 31 of 31 cases IDENTICAL to the previous
  image (4 concurrent equal to the 4 solo, resumes, 100K prompt). `PREFILL_INTERLEAVE_MS` defaults to 250 (0: off).
  An earlier version of 0005 written here was dropped for the pull request's, which joins the Engram read-ahead only when another stream wants a round.
- memguard is looser (issue #4): the default floor goes from 4 to 2.5 GiB and a kill needs the memory to stay under it for `MEMGUARD_HOLD_S` (4)
  seconds without once coming back over it; under `MEMGUARD_HARD_GIB` (1) in two samples 0.25 s apart it still kills at once. A dip that
  recovers is logged with its length and lowest value, not killed. Measured here: a 120K-token cold prompt beside a decoding stream took
  the head to 3.3 GiB, over the old 4 GiB floor. The decision logic was tested with a fake `/proc/meminfo` and a stub `docker` (a dip that
  recovers, a sustained dip, a crash under the hard floor, flapping); no rank was killed or spared by it on the pair yet.
- Issues [#2](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/2),
  [#3](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/3),
  [#4](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/4) (reported by lukemdanastasi): `TF_REF` moves from
  `3ff3b2ac` to `629c524` (the branch tip of 2026-10-19). It brings `9f82099` (a long prompt pass lets streams near their
  `max_tokens` finish before the next pass; kept prompts hold their extent), `629c524` (a shared prefix no longer stales the first
  conversation's kept states) and the template and JSON-writer fixes. `zig/patches/0003` (cache placement) is removed: the engine does this
  itself now and the patch no longer applies. Image `tensorfold-dsv41:exl3-tp2-bd95cdfc712d`; the engine's host tests pass with patches 0001, 0002 and 0004
  applied (`zig build test`: 21/21 steps, 221/221 tests). **Served on the pair** (2026-10-19, `tools/smoke.py` passes): cold prompts of 131K and 262K
  tokens prefill at 1,608 and 1,868 tok/s; `tools/prompt_reuse.py` resumes 99-100% of a 159K and a 261K-token history after another
  conversation's request (1.5-1.9 s a turn). `MemAvailable` on the head (6.5 GiB after the load) fell to 4.9 GiB at 159K, 4.2 GiB at 261K and
  **3.3 GiB** while a 120K-token cold prompt prefilled beside a decoding stream: under the default 4 GiB `MEMGUARD_GIB` (this pair runs 2.5).
  Issue #3 is **not** helped by the pin: that decoding stream got no token for 90.1 s while the other prompt prefilled (16 tokens in 90 s). Not fixed, because they are engine behaviour: prompts with images run whole and keep nothing (#2); a prompt pass runs
  to completion before other streams decode and a cancel waits for it (#3, only the tip's narrow mitigation applies).
  For #4 `start.sh` now reports `MemAvailable` on both Sparks after the load and warns when it is within 3 GiB of `MEMGUARD_GIB`, and the
  README says what holds the memory above the floor (nothing at run time) and what to do on a shared head.
- First version: DeepSeek-V4.1-Flash-1017 EXL3 2.9 bpw on two DGX
  Sparks, TensorFold's native Zig engine with BertholomusAI's `dsv41` family (`deepseek-v41-zig` @ `3ff3b2ac`), their kit
  (`abe07c7`) and their weight-file tool (`deepseek-v41-zig-tp4` @ `5940208`). Scripts adapted from the GLM-5.3-Flash
  recipe. Not served yet: see the README's Status.
- From the GLM-5.3-Flash recipe: the node and NFS helpers, `stop.sh`, the start banner, the layered settings,
  `scripts/zig_flags.py` (run by `start.sh` against the image's `capabilities --json` before anything is stopped),
  `scripts/publish-image.sh` and the registry pull, the API checks in `tools/` (`toolcheck.py`, `needle.py`,
  `end_of_turn.py`, `anthropiccheck.py`), the Hermes Agent page and the `.github` templates. Not ported, because they read
  the GLM Python engine's `/health` counters or its prompt cache, patches or settings: `tools/hermes_benchmark.py`,
  the pool, kept-state, display-KV and CPU/GPU tests, the spill tier, `SHARED_PREFIX`, the three and four Spark scripts,
  and the Ablit weights. (`tools/prompt_reuse.py` is ported since, with its cached-token lookup adapted.)
- `model/chat_template.jinja` writes each piece of the prompt out as it is made instead of adding it to one growing
  string (fix by hashd1ve, issue #1): rank 0's host memory no longer grows with messages x prompt length (40K tokens in
  2,000 messages: +1,555 MiB before, +244 MiB after, as the issue measured). The rendered prompt is identical (3,000 random
  conversations compared on jinja2).
- `stop.sh` counts running requests from the native server's `/health` (`live.connections`).
- Served and measured on one pair of Sparks (README, Status). With sparkDash's real prompts:
  prefill ~2,140-2,180 tok/s from 8K to 64K prompts (2,000 at 256K), decode 74.9 tok/s (prose) and 109.9 tok/s
  (code) for one stream, 130.0 and 155.5 tok/s for four. `tools/bench.py`'s random-word prompts give less decode (55-61 tok/s, 113-117 for four): the drafter
  cannot predict them.
- Both GPUs must share one clock ceiling: a Spark locked at 1,800 MHz against 2,200 MHz on the other cost ~3-6% of prefill
  and ~3% of decode (TP=2 meets twice a layer, so the slower GPU sets the pace).
- Rank 0 reads Engram's tables from local disk (`HEAD_ENGRAM_DIR`): over NFS a random read took ~940 us against ~90 us
  locally, and prefill was ~690-890 tok/s instead of ~1,500-2,000.
- Memory safety: `scripts/memguard.sh` (kills a rank's container under `MEMGUARD_GIB`), the `MIN_AVAIL_GIB` preflight, setup
  stops a running server before it builds or downloads, and `HEAD_ENGRAM_DIR` is checked (both shards, exact sizes) before
  anything starts.
- `HEAD_NFS_SERVER` / `HEAD_NFS_VOLUME`: rank 0 reads the checkpoint over NFS through a docker volume (sshfs does not work:
  it lists files as type "unknown" and the engine skips them).
- `API_KEY=1`: an opt-in API key (off by default; the API is open on the network otherwise).
- `tools/bench.py`, `tools/smoke.py` and `tools/prompt_reuse.py`.
- Engine patches in `zig/patches/` (off by default; bit-identical to the unpatched image on 31 of 31 prompts): prompt-cache placement
  (`TF_DS_CACHE_PLACEMENT=1`, **on**: a resumed turn no longer misses the cache because another conversation's kept rows were in
  the way), a second Engram AIO ring (`TF_DS_ENGRAM_LANES=2`, off: 1.5-2.6% slower) and a prefill indexer row split
  (`TF_DS_IDX_SPLIT=1`, off: no measurable gain). `tools/exact.py` records and compares replies.
- `zig/patches/0004-call-gate.patch`: the engine enforces `tool_choice` `"required"` and a named function (taken from the spark1/spark2
  deployment's copy; built into the running image `exl3-tp2-7c9bf5d36350`: required, named, streaming and thinking-on requests
  return valid tool calls, auto/none/absent are unchanged).
- `RANK1_PROFILE` (rank 1 `--profile`); both GPUs must share one clock ceiling; each Spark can run from a local copy of the
  cache (no NFS), with `PREPARE=0`.
- `zig/patches/0064-dsml-opener-short-payload.patch` (always on): a tool-call block (`<tool_call>`, `<|tool_call>` or
  `<x:tool_call>`) whose payload opens with a DSML opener but is shorter than that opener and its closer together made
  the parser cut both from it, a slice past the payload's start; a safety-checked build panics there, and the served
  build has no such checks and reads out of bounds. Such a payload now reads as no DSML block, and the block is handled
  as any other tool-call block that is not a call. Every payload long enough parses exactly as before: the guard returns
  the same slice. Tests in `zig/src/server/tool_parse_test.zig` and, end to end through the chat, Responses and
  Messages routes, `zig/src/server/dsml_stream_test.zig`. The same fix as `0053` of the 4-Spark recipe
  ([pull request #50](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/50)). By **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- `zig/patches/0065-dsml-value-holds-closer.patch` (always on): DeepSeek-V4.1 writes DSML parameter values unescaped, so
  a value can hold its block's own closer (a file about DSML). The parser ended the block at that closer, inside the value:
  the call was lost and the tags after the value reached the reply's text. The parse now reads a reply two ways,
  its blocks ended at their first closer and ended past any closer inside a parameter value, and takes the second
  reading only when it gives more calls after the call limit, so the reading taken never has fewer calls; on a tie, and
  for a block it cannot read, the first closer ends the block as before, and a reply whose blocks read the same both ways
  parses exactly as before. `TENSORFOLD_TOOL_STREAM` (read at startup) picks how a stream with tools sends the calls.
  `live`, the default, keeps `0048`'s live streaming (a call's header when its invoke name is whole, string values as
  they decode): at a closer inside a value the stream sends the value up to that closer, waits until the text says where
  the block ends and streams the rest of the value, and completes such a block's calls when the reply ends, only if the
  whole reply's parse returns exactly those calls (otherwise they stay open). A stream that hits `max_tokens` ends as
  `length` (Messages `max_tokens`, Responses `incomplete`) whatever calls it sent. A reply cut inside a call or a
  misformatted block can still leave a partial call, as before this patch.
  `hold` sends the prose up to the first tool-call opener and, when the reply ends, the rest of the content and the
  calls the whole reply has (the 4-Spark recipe's streaming): no partial calls, at the cost of the call's first bytes
  arriving at the reply's end. On a pair, The Grill's streamed fixed-tool step (a 41-token call): first tool bytes
  587/592 ms live, 813 ms hold (main 599 ms); a 14,896-character Write's first bytes at 0.8 s live, 45.7 s hold. In
  both modes the keep-alive ping counts the silence the client hears, and `/v1/responses` streams get it too; requests
  without tools and non-streamed replies are the same in both. Tests in `zig/src/server/tool_parse_test.zig`,
  `dsml_stream_test.zig` (the chat, Responses and Messages routes, every two-round split, replies cut by `max_tokens`,
  an end token or a stop string), `dsml_fuzz_test.zig` (6,000 random replies whose values hold the closer stream the
  parse's calls byte for byte) and `dsml_hold_test.zig` (`hold` against the hold-only build, event for event). The same
  parse as `0052` of the 4-Spark recipe
  ([pull request #49](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/49)); the
  live streaming is `0048`, by **[nuk3s](https://github.com/nuk3s)**. By **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- `zig/patches/0066-load-prefetch.patch` (`TF_DS_LOAD_PREFETCH`, on; `0` turns it off): the rank cache is read ahead of
  the weight loader. The loader reads the entries it does not read as a span one at a time, in file order, each read
  waiting on the disk; eight threads now `pread` those parts of the file in 32 MiB chunks up to 4 GiB past the loader's
  furthest read and drop the bytes, so the loader's own reads come from the page cache. The weights are unchanged.
  This engine reads each layer's expert entries whole with direct reads, which the page cache does not serve, so the
  read-ahead skips them, and the gain is smaller than on the 4-Spark recipe: on a pair, each rank's weight file evicted
  from the page cache before each of three cold starts, rank 0 loaded in 34.9 s on average against 36.5 s without the
  patch (36.8 s with `TF_DS_LOAD_PREFETCH=0`); greedy replies identical, prefill, decode and The Grill's tool step
  unchanged. A `pread` cannot be interrupted, so on a hard-mounted NFS file an outage would hold the load's end until the
  read returns; the recipe reads its weight files from local disk. Tests in `zig/src/families/dsv41/weights.zig` (the
  plan; the threads read every planned byte before the loader, which reads the same bytes; the lead holds them back
  until the loader's reads move it; finish while they wait; a chunk past the file's end; a read that fails). The 4-Spark
  recipe's `0046` ([pull request #20](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/20)),
  by **[shalk3](https://github.com/shalk3)**; ported by **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- `zig/patches/0067-orphan-dsml-closer-diagnostic.patch` (always on): a reply whose whole answer is DSML closing tags (both
  spellings) and whitespace, with tools offered, gets `tensorfold.tool_parse_warning: "orphan_dsml_closers"` in the whole
  reply, in a chat stream's finish chunk and in a `/v1/responses` stream's final response (Messages carries no
  `tensorfold` fields), and a log line with the reply id. Diagnostic only: content, token ids, usage and the finish reason
  are unchanged, no call is invented and no retry started. The check reads the answer the finish parses (after the think
  split, or the Harmony split with thinking off), which for such a reply holds no opener, so the parse returns no call in
  either `TENSORFOLD_TOOL_STREAM` mode. On a pair, ordinary and tool-call replies logged no warning. Tests in
  `zig/src/server/output_diagnostics.zig` and `zig/src/server/dsml_stream_test.zig` (the three routes, live and hold,
  whole and streamed, thinking on and off, with and without tools, ended by the end token or cut by `max_tokens`, and
  Harmony answers: every reply the same with and without the diagnostic once ids and times are set aside). `0043` of the
  4-Spark recipe ([pull request #32](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/32)),
  by **[SvangenStudios](https://github.com/SvangenStudios)**; ported by **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- `zig/patches/0068-rdma-proxy-cpus.patch` (off unless set): `TF_DS_RDMA_CPUS` pins the RDMA ring's proxy thread to one
  CPU. The proxy busy-polls while the ranks decode and holds a core at 100%; unset, it keeps the affinity it inherits, as
  before. The value is read as on the 4-Spark recipe, `a,b,c` in the four-node order; the pair's one proxy takes the
  first, so `TF_DS_RDMA_CPUS=0` pins it to CPU 0 (on a GB10, CPUs 0-4 and 10-14 are Cortex-A725 at 2.8 GHz, 5-9 and 15-19
  Cortex-X925 at 3.9 GHz). A word that is not a CPU number, or a CPU the kernel refuses, leaves the proxy unpinned with no
  message. The proxy thread is named `tf-rdma-proxy`, so `ps -L` shows it and `taskset -pc <tid>` shows where it runs.
  The main thread is not pinned. `start.sh` forwards `TF_DS_*` to both ranks, so `export TF_DS_RDMA_CPUS=0` in
  `scripts/local.sh` is enough. On a pair, one run per setting under a four-stream load, the proxy pinned to a
  Cortex-A725 core showed no large temperature change (the thread that drives the GPU also holds an X925 core at 100%),
  so the default stays unpinned. Tests in `zig/src/families/dsv41/rdma_env.zig` and `rdma.zig`. The setting comes from
  `0001` of the 4-Spark recipe, by Mia's AI Lab, after **[making](https://github.com/making)**'s measurement there
  ([#40](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/issues/40)): 59-67 °C pinned
  against 70-81 °C unpinned with three proxies on a four-GB10 ring, no throughput change. Ported by **Hector Isaza
  ([hecisaza](https://github.com/hecisaza))**.
