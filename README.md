<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks with TensorFold</h1>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash-1214** from two NVIDIA DGX Sparks (GB10, 128 GB each, linked by their ConnectX-7 ports)
through an OpenAI-compatible API, with the full **1,048,576-token window**, **image input**, tool calling, thinking on
or off, and **DSpark** speculative decoding from the checkpoint's own draft blocks, using
[TensorFold](https://github.com/ashhart/TensorFold)'s native Zig engine and the 2.9 bit EXL3 quantization
[`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
(~198 GiB, 41 shards, `mul1` EXL3 v3; Engram's tables are the unquantized shards 47/48 of its 1214 base model).
The earlier 1017 EAQ v1 pack remains available by setting `MODEL_ID=Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`.

- **API:** OpenAI-compatible, model id `DeepSeek-V4.1-Flash-1214`, port 8888.
- **Engine:** TensorFold native (Zig 0.17.0), BertholomusAI's `dsv41` family at TP=2, one rank on each Spark.
- **One command** on the first Spark: `./start.sh` sets up both Sparks and starts both ranks; `./stop.sh` stops them.
- **Optional:** a [systemd user service](docs/systemd.md) to supervise both ranks (you copy and enable it; the recipe installs nothing),
  and `ABLIT=1`, the matching [Keys overlay by drowzeys](docs/abliterated.md) (needs your Hugging Face token and gated access).

## Performance

Measured on one pair of **headless** Sparks (neither runs a desktop or GUI) serving **DeepSeek-V4.1-Flash-1214 EXL3 v3**
(`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` @ `8aa45ea4`), with both GPUs capped at 2,200 MHz,
the configuration in [`.env.example`](.env.example) at the time of these runs: `CONTEXT=1048576`, `POOL=3276800`,
`DISPLAY_KV_MIB=2032`, `PARALLEL=4`, `MAX_TOKENS=65536`, spill 64 GiB, FP8 MoE and dense projections on,
`ENGRAM_WKV_FP8=1`, `TF_DS_ENGRAM_DEDUP=1`, `TF_DS_IDX_SPLIT=1`, `ENGRAM_AIO=1`, `TF_DS_ENGRAM_LEAD=1` (long prompts),
`TF_DS_ENGRAM_AIO_FROM=70000`, T25/T26/T27 off. Up to 4 streams,
drafts on, real prose and code prompts, sparkDash's cells (5 reps each; reproduced on 2026-12-20 with
`tools/sparkdash_bench.py` on the final image `tensorfold-dsv41:exl3-tp2-e1b7c4ab28b5`, waiting for both Sparks to cool
to <=60 C before each measurement; BF16 Engram exchange `0089`, the `0090` profile/Engram AIO threshold and the
`0091` MoE FP8 prefill slab-48 change on):

| Decode, tok/s (aggregate, per stream, TTFT) | 1 stream | 2 streams | 3 streams | 4 streams |
| --- | --- | --- | --- | --- |
| Prose, temperature 0, thinking off, top_k 20 | 74.2 (TTFT 129 ms) | 110.0 total, 56.2 each (TTFT 228 ms) | 133.3 total, 45.5 each (TTFT 303 ms) | 157.2 total, 41.0 each (TTFT 378 ms) |
| Prose, temperature 0.7, thinking on, top_k 20 | 61.9 (TTFT 205 ms) | 84.7 total, 45.0 each (TTFT 329 ms) | 100.7 total, 35.6 each (TTFT 436 ms) | 114.0 total, 30.0 each (TTFT 544 ms) |
| Code, temperature 0, thinking off, top_k 20 | 118.2 (TTFT 195 ms) | 151.2 total, 77.0 each (TTFT 288 ms) | 167.0 total, 57.8 each (TTFT 401 ms) | 162.1 total, 43.2 each (TTFT 497 ms) |
| Code, temperature 0.7, thinking on, top_k 20 | 67.7 (TTFT 261 ms) | 95.7 total, 52.3 each (TTFT 387 ms) | 111.1 total, 41.0 each (TTFT 520 ms) | 123.2 total, 33.9 each (TTFT 649 ms) |

| Prefill, prompt tokens | 4K | 8K | 16K | 32K | 64K | 128K | 256K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tok/s | 3,280.9 | 3,278.9 | 3,348.9 | 3,357.6 | 3,288.0 | 3,159.1 | 3,056.1 |
| TTFT | 1.43 s | 2.68 s | 5.08 s | 9.94 s | 20.12 s | 41.68 s | 85.96 s |
| Prompt tokens counted | 4,118 | 8,209 | 16,404 | 32,789 | 65,555 | 131,095 | 262,168 |

To reproduce these exact cells, run `python3 tools/sparkdash_bench.py` on the Spark head (stdlib only;
source protocol: `MiaAI-Lab/sparkDash` commit `1a728d0`). It recreates sparkDash's decode cells (prose/code,
temperature 0 / 0.7, thinking off/on, `top_k=20`, concurrency 1-4, 5 reps per cell, 400-token outputs)
and prefill cells (4K-256K, sparkDash repeats/warmups/overhead calibration), prints markdown tables in
the same shape, and waits for BOTH Sparks to cool to <=60 C (`--max-temp-c`) before every warmup,
calibration or measured request so results are not thermally limited.

### Engine patches

The image carries the patch series in [`zig/patches/`](zig/patches/README.md). Each measured patch, its A/B
numbers, its gates and its rollback switch are in the [CHANGELOG](CHANGELOG.md); the live values are in
[`.env.example`](.env.example). The largest prefill gains on this pair are FP8 E4M3 routed-MoE (`0075`,
+19.5-22.0 % at 8K-128K) and FP8 E4M3 dense MLA projections (`0079`, +2.5-7.2 %); both are on and self-check
against the bf16 path on their first calls. Ladder checkpoints (`0074`) make a cancelled long prefill resume from
its last 64K rung. `0082-exl3-v3-plain-f16` (with `zig/patches-inputs/0003`) loads the 1214 EXL3 v3 pack's plain
F16/BF16 linears (compressor, indexer, sliced Engram `wkv`) and its renamed Markov-head tensors; old EXL3 packs
take the unchanged path. `0084-ds41-prefill-ports` adds exact 4-gram Engram row dedup (`TF_DS_ENGRAM_DEDUP`)
and a balanced strided indexer row split in the existing `TF_DS_IDX_SPLIT` path; both are bit-identical and
pinned on in `.env.example`. `0086` (port of PR #277) keeps offered tools in the rendered prompt on
`tool_choice: none` so the session prefix cache stays warm; `0087` (port of PR #262's parser recovery plus a
lane-host test fix) recovers DSML invokes after aborted orphan parameter openers; `0088` (port of PR #263)
adds FP8 Engram `wkv` (`ENGRAM_WKV_FP8=1` default; `0` keeps BF16), validated on the Spark pair
with the build/test plan in
[docs/prefill-decode-ports-test-plan.md](docs/prefill-decode-ports-test-plan.md) and the agent prompt in
[AGENT.md](AGENT.md). `0089` keeps the Engram projection in BF16 and exchanges BF16 instead of FP32 across
the ranks (bit-identical; prefill +2.0–2.6% in A/B/A, and the final full run above is +0.7–4.9% faster than
the previous table at 4K–256K); the investigation is in
[docs/perf-investigations.md](docs/perf-investigations.md). `0090` (profile/graph-timer diagnostics plus the Engram
prompt AIO/LEAD threshold) keeps short prompts on the reader pool and reads long prompts (>= 70,000 tokens,
`TF_DS_ENGRAM_AIO_FROM`) with AIO/`TF_DS_ENGRAM_LEAD` a chunk ahead: 128K +1.6% and 256K +2.5% in the final full run
(256K TTFT 89.95 -> 87.76 s), with 4K-64K and decode within run-to-run noise; details in
[docs/perf-followup-plan.md](docs/perf-followup-plan.md) and [docs/prefill-knob-sweep-plan.md](docs/prefill-knob-sweep-plan.md).
`0091` raises the MoE FP8 prefill `x_rot` slab from 32 to 48 items (bit-exact scheduling change; +0.6-1.3% in the
sweep and +0.3-0.6% in A/B/A across 8K-256K, decode flat; the final full run above is +0.7-3.2% vs the previous table
at 4K-256K, with 256K TTFT 87.76 -> 85.96 s); details in [docs/measurements.md](docs/measurements.md).
Every code or patch change must pass the host test
suite 100% before merge — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Requirements

- **Two DGX Sparks** (or two GB10 systems with 128 GB unified memory) with nothing else large on them: the weights take ~98 GiB a
  Spark, and `start.sh` refuses to start unless `MIN_AVAIL_GIB` (112) is available on each.
- **The same GPU clock ceiling on both** (`nvidia-smi -lgc 0,2200`): the ranks meet twice a layer, so the slower GPU sets the pace.
- **A direct ConnectX-7 link** (a QSFP cable, an IPv4 address on each end in one private subnet, a RoCE v2 GID); address both PCIe
  "twin" netdevs of the port on each Spark and both are used as rails.
- **Key-based ssh** from the head (which runs `./start.sh` and the API) to the worker; Docker with the NVIDIA runtime on both; `git`,
  `python3` and the `hf` CLI on the head.
- **Disk:** ~505 GB on the head plus ~25 GB for the image; ~310 GB on the worker plus the image.
- **NFS:** the worker mounts the head's Hugging Face cache read-only (or both Sparks run from a local copy).

The details, including the NFS setup and its troubleshooting, are in [docs/requirements.md](docs/requirements.md).

## Quick start

On the head:

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks.git
cd DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks
cp .env.example .env                             # the tested HEADLESS pair values; edit WORKER (API_KEY=1 in the example)
cp scripts/local.sh.example scripts/local.sh     # optional: the measured NCCL prefill bundle (WORKER may live here too)
DRY_RUN=1 ./start.sh                              # prints what it would do; changes and starts nothing
./start.sh
```

`WORKER` is the worker's ssh target. The ranks talk over the route to it: if it is on another network than the link, set
`FABRIC_PEER` to the worker's CX7 address. The worker needs no copy of this repository.

The first run sets up both Sparks ([what it does](docs/how-it-works.md)): the image on each (three Zig builds, ~6 minutes on a Spark), the checkpoint (~198 GiB)
and Engram's tables (~203 GB) downloaded on the head, the kit checked, both ranks' weight files written, Engram's tables
repacked per rank (~94 GiB a Spark by default, `ENGRAM_PACKED=1`, see [Engram packing](docs/engram-pack.md)) and rank 1's
weight file on the worker's disk. Later starts load ~98 GiB of weights on each Spark. `start.sh` shows each
step and the server's log, runs a smoke test through both ranks, and prints `DeepSeek-V4.1-Flash-1214 is now LIVE!
on port 8888` with the endpoint.

Any OpenAI client works with `base_url = "http://<head-address>:8888/v1"` and the model `DeepSeek-V4.1-Flash-1214`.
The model thinks before it answers unless a request turns thinking off, so give replies enough `max_tokens`.

```bash
./start.sh restart                                       # restart both ranks, e.g. after changing a setting
./stop.sh                                                # stop both ranks and free their GPU memory
docker logs -f dsv41-1017-exl3-tf                        # rank 0's log (here)
ssh <worker> docker logs -f dsv41-1017-exl3-tf           # rank 1's log (why it exited, if it did)
python3 tools/validate.py http://<head-address>:8888 --model DeepSeek-V4.1-Flash-1214   # text, thinking, tools, image, long prompt
API_URL=http://<head-address>:8888 python3 tools/toolcheck.py    # also needle.py (a passphrase in ~195k tokens), end_of_turn.py
```

## Switching between the two supported models

The recipe serves the **new 1214 EXL3 v3** pack by default and also supports the **earlier 1017 EAQ v1** pack.
You switch with one setting in `.env` (or `MODEL_ID` in the environment / `scripts/local.sh`):

| Model | `.env` line | Checkpoint | Engram tables |
| --- | --- | --- | --- |
| **1214 EXL3 v3 (default)** | leave `MODEL_ID` unset/commented | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` @ `8aa45ea4` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa` |
| **1017 EAQ v1** | `MODEL_ID=Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` | `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` @ `45ee5d0f` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e10` |

To serve the earlier 1017 EAQ v1 model instead, add this line to `.env`:

```bash
MODEL_ID=Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw
```

Its revision and the matching 1017 Engram are derived automatically from `MODEL_ID`. To switch back to the 1214
default, remove or comment out that line. Then run `./start.sh restart` (use `./scripts/prepare.sh` first if the selected
model's files are not cached yet; each model keeps its own revision-keyed cache/rank-cache/Engram folders, so switching
back does not re-download the other one). EAQ v1.1 is not supported. The two packs have different weights, so don't
compare their outputs bit-for-bit.

## Main settings

Settings come from the environment, `scripts/local.sh` or `.env`; every setting and its default is in
[`scripts/config.sh`](scripts/config.sh), and [docs/configuration.md](docs/configuration.md) explains them. The ones you are likely to touch:

| Setting | Default | |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | | the worker's ssh target, and its CX7 address if it is on another network than the link |
| `CONTEXT` | 1048576 | the most positions one request may use; on a head that carries other software, 524288 is the practical limit ([memory](docs/memory-and-safety.md)) |
| `PARALLEL` | 4 | requests at once (the family was measured at 4) |
| `THINKING`, `REASONING_EFFORT` | 1, empty | think first unless a request turns it off; the default effort |
| `DRAFTS` | 1 | the checkpoint's DSpark draft blocks (drafted replies equal plain ones) |
| `MODEL_ID` | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | model selector; set `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` for the earlier 1017 EAQ v1 pack — see [Switching between the two supported models](#switching-between-the-two-supported-models) |
| `ENGRAM_PACKED` | 1 | `1`: per-rank packed Engram row shards (~94 GiB a Spark, one read per row); `0`: the original safetensors tables — see [Engram packing](docs/engram-pack.md) |
| `ENGRAM_WKV_FP8` | 1 | `0088`: `1` (default) uses FP8 Engram `wkv` (lossy, cos ~0.9996; Spark prose/coding eval showed no regression, cold prefill +1.3-2.1%); `0` keeps the BF16 cuBLAS plain path |
| `ABLIT` | 0 | `1` applies the Keys overlay ([abliterated mode](docs/abliterated.md)) |
| `API_KEY` | 0 | `1` makes rank 0 require a key; the API is open on the network by default |
| `HOST`, `PORT`, `SERVED_NAME` | 0.0.0.0, 8888, `DeepSeek-V4.1-Flash-1214` | |
| `MIN_AVAIL_GIB`, `MEMGUARD_GIB` | 112, 2.5 | the memory `start.sh` demands, and the floor under which `scripts/memguard.sh` kills a rank |
| `SPILL_GIB`, `KV_SHARD`, `POOL` | 0 (off), 0 (off), empty | [spill v2 and KV sharding](docs/spill-and-kv-sharding.md) |
| `DISPLAY_KV_MIB` | 0 (off) | **headless only** (`0039`): MiB of the GB10's display reservation to put the KV caches on (whole 16 MiB steps up to 2032); the shipped example uses `2032` with `POOL=3276800` (1,827 MiB on the reserve, 957 MiB in normal memory). A Spark running a desktop, or display KV off, leaves it 0 |

Extra arguments to `./start.sh` go to rank 0's `tensorfold-native serve` after the defaults; every `TENSORFOLD_*`, `TF_DS_*`,
`TF_FILL_*` and `TF_SPILL_*` variable you set goes to both ranks.
`TENSORFOLD_TOOL_STREAM=hold` makes a stream with tools send its tool calls whole when the reply ends instead of as they
decode (`live`, the default; `zig/patches/README.md`, `0065`).

## Documentation

- [Contributing](CONTRIBUTING.md): the test gate (tests must pass 100% on every code change)
- [Requirements](docs/requirements.md): hardware, link, ssh, disk, NFS and what gets downloaded
- [How `start.sh` and `prepare.sh` work](docs/how-it-works.md)
- [Configuration](docs/configuration.md): every setting, and the log settings
- [Engram packing](docs/engram-pack.md): `ENGRAM_PACKED=1` (default), disk, verification, rollback and cleanup
- [Memory and safety](docs/memory-and-safety.md): `CONTEXT` and `POOL`, admission, `memguard`, the head's headroom
- [Spill v2 and KV sharding](docs/spill-and-kv-sharding.md) (ported, off by default) and [the port's settings](docs/PORT-RECIPE.md)
- [Abliterated mode](docs/abliterated.md)
- [Status and measurements](docs/measurements.md): what was checked, the official benchmarks and their history
- [Prefill/decode backports](docs/prefill-decode-ports.md) (`0086`–`0088`), [performance investigations](docs/perf-investigations.md) (`0089`), the [Spark test plan](docs/prefill-decode-ports-test-plan.md) and the [agent prompt](AGENT.md)
- [The engine](docs/zig-engine.md), [systemd](docs/systemd.md), [Hermes Agent](docs/hermes-agent.md), [fork deploys](docs/FORK-DEPLOY.md)
- [Engine patches](zig/patches/README.md), [CHANGELOG](CHANGELOG.md), [CREDITS](CREDITS.md)

## Repository layout

```
start.sh, stop.sh            start and stop both ranks
scripts/config.sh            every setting and its default (layered: environment, scripts/local.sh, .env)
scripts/nodes.sh             the worker over ssh, the CX7 link and its RoCE rails, NFS volume, NCCL settings
scripts/prepare.sh           image, downloads, kit, token map, weight files, the worker's NFS volume and disk
scripts/memguard.sh          the memory watchdog start.sh runs on both Sparks (kills a rank's container below MEMGUARD_GIB)
scripts/zig_flags.py         start.sh's check of rank 0's serve flags against the image's `capabilities --json`
scripts/port.sh              the ported features' settings (spill v2, KV sharding, POOL), checks and engine mapping
scripts/port_test.sh         checks of scripts/port.sh (no Sparks needed)
scripts/port-patches.sh      exports engine work after the port's series as zig/patches/0024-..., checked on a clean TF_REF
scripts/publish-image.sh     pushes the built image to ghcr.io (only on purpose)
zig/Dockerfile, zig/patches  the engine image; patches to the pinned engine (see `zig/patches/README.md`)
model/chat_template.jinja    the chat template rank 0 serves
tools/validate.py            an end-to-end check of a running server
tools/bench.py               prefill, decode, multi-stream and needle measurements as JSON, with `--compare A.json B.json`
tools/sparkdash_bench.py     sparkDash protocol decode/prefill benchmark cells (cooldown, fresh salts, JSON/Markdown)
tools/prefill_consistency.py repeat sparkDash short-prefill runs across boots and summarize median/variance/CV
tools/determinism_probe.py    repeated fixed greedy prompts to probe token-hash determinism (serial/parallel/fresh prefix)
tools/exact.py               records a server's replies (token hashes) on a fixed prompt set and compares two records: proves a new image equals the old one
tools/smoke.py               a quick correctness check: health, stop strings, streaming, a tool call and its result
tools/prompt_reuse.py        a conversation resumes from its kept prompt state (from the GLM-5.3-Flash recipe)
tools/toolcheck.py, needle.py, end_of_turn.py, anthropiccheck.py   single checks, from the GLM-5.3-Flash recipe
tools/claims/                checks of a patch's promise against a running server
docs/zig-engine.md           how the pieces fit, and what is not verified
docs/measurements.md       what was checked and measured on a pair of Sparks
docs/requirements.md, how-it-works.md, configuration.md, engram-pack.md, memory-and-safety.md, abliterated.md, spill-and-kv-sharding.md
                             the recipe's setup, settings and safety notes, one page each
docs/PORT-RECIPE.md          the GLM port's settings, their engine mapping, deploy and rollback
docs/FORK-DEPLOY.md          updating and rolling back the port fork that serves on gx10-a
docs/hermes-agent.md         Hermes Agent as a client (by Steve Darlow)
```

## License

This recipe's own code, scripts and documentation: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). The weights keep
their own MIT license (DeepSeek's; Mia's AI Lab's quantization). TensorFold, BertholomusAI's fork and kit, and the other
third-party parts keep theirs ([`NOTICE`](NOTICE)).

## Credits

- **[DeepSeek](https://huggingface.co/deepseek-ai)**: DeepSeek-V4.1-Flash-1214, its weights, its DSpark draft blocks, its
  Engram tables and its reference inference code (MIT).
- **Mia's AI Lab** ([Mia-AiLab](https://huggingface.co/Mia-AiLab)): the 1214 EXL3 v3 2.9 bpw quantization served by default,
  [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
  (MIT), the earlier 1017 EAQ v1 pack
  [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw)
  (selectable with `MODEL_ID`), the earlier 1017 release
  [`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw) whose
  per-tensor widths they equal, and the official 1214 chat template (`model/chat_template.jinja`).
- **[turboderp](https://github.com/turboderp-org)**: [ExLlamaV3](https://github.com/turboderp-org/exllamav3), the EXL3 format
  and its quantizer (MIT).
- **[drowzeys](https://huggingface.co/drowzeys)**: authored the optional [Keys abliteration overlay and Mia EAQ 2.9 bpw
  application script](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated/tree/0bdc2036113c4fdda38ef6005b3cbc0bc0dfa0f0)
  used by `ABLIT=1` (MIT).
- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart ([ashhart](https://github.com/ashhart)) and the
  TensorFold contributors (Apache-2.0): the native Zig engine and its OpenAI-compatible server.
- **[BertholomusAI (Albert Lee, @bertholomus)](https://github.com/bertholomus)** (Apache-2.0): the DeepSeek-V4.1-Flash
  family on TensorFold's native engine (the two-node tensor-parallel split, the EXL3 kernels' use, Engram, DSpark drafting,
  the RDMA ring, the vision tower), in their fork
  [bertholomus/TensorFold, branch `deepseek-v41-zig`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig) at
  [`fbbc971`](https://github.com/bertholomus/TensorFold/commit/fbbc97132cd004237d9887b8d3185896efaedc5c) (the pin of pull request #77), and its
  weight-file and token-map tools, in their branch
  [`deepseek-v41-zig-tp4`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig-tp4) at
  [`5940208`](https://github.com/bertholomus/TensorFold/commit/59402086381a42c74d53053443224eec2790b4c5); the kernel kit,
  the served settings and the two-node launch commands, in their recipe
  [bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10) at
  [`abe07c7`](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/commit/abe07c7d509a0199cc7fec15263be2aa52ac652f).
  Commits in that branch by [sayyidfareed](https://github.com/sayyidfareed) (RDMA GID and MTU),
  [Lucas Peters](https://github.com/lucas-peters) (indexer alignment; the kit's `_topk_sel` variant), lepetitprince716-prog
  (expert-run loading), LeetJoe (image placeholder escaping) and Manrique ([hashd1ve](https://github.com/hashd1ve)) (kept-state fixes,
  the prompt pass in pieces, image prompt states, DSML tag reading).
- **[Coinupbtc](https://github.com/Coinupbtc)** (@Coinupbtc) authored `zig/patches/0005-prefill-interleave.patch`, in
  [pull request #5](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/5) (commit [`27e02c6`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/5/commits/27e02c605eae0997ed9161baaf583dd3ad431bb3)): decode rounds and cancels for the other live streams between the chunks of a long prompt pass.
- **Hector Isaza** ([hecisaza](https://github.com/hecisaza)) authored `zig/patches/0035-engram-lead-failure-paths.patch`, in
  [pull request #79](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/79) (commit
  [`549f473`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/79/commits/549f473d4a5fd2ba39dc6eb666255a18bece098e)):
  an Engram prompt read that fails on one rank ends the pair instead of hanging it, a table shorter than the hasher's row range is
  refused at start, and the Engram readers and the AIO, `Model.open`, `Pool.init` and `Tables.open` failure paths release what they made.
  Hector Isaza also wrote `tools/claims/0046-server-get-delete-body-discard.sh`, with the verify step of [inference-agent-kit](https://github.com/hecisaza/inference-agent-kit).
  He also authored `zig/patches/0064-dsml-opener-short-payload.patch`, the parser guard first written as `0053` of the
  4-Spark recipe ([pull request #50](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/50)),
  and `zig/patches/0065-dsml-value-holds-closer.patch`, the DSML value fix first written as `0052` there
  ([pull request #49](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/49)).
- **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) authored `zig/patches/0049-first-draft-depth.patch` (a stream's first drafts after its prompt take the head's depth), in [pull request #104](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/104).
- **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) authored `zig/patches/0050-draft-calibration.patch` (`TF_DS_T25_DRAFT_CAL`, the per-stream draft calibration), in [pull request #105](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/105).
- **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) authored `zig/patches/0051-prompt-rows.patch` (`TF_DS_PROMPT_WINDOW_ROWS` and `TF_DS_PROMPT_GEMM_ROWS`), in [pull request #106](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/106).
- **Christopher A. Williamson** ([cawilliamson](https://github.com/cawilliamson)) authored `zig/patches/0046-server-get-delete-body-discard.patch`, in
  [pull request #37](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/37) of the 4-Spark recipe (commit
  [`0430154`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/37/commits/0430154e85ed00702a76989f7ba83282eb3eefd8)):
  a `GET` or `DELETE` body is read and dropped before its route, so a kept connection cannot hand those bytes to the next request.
- **[shalk3](https://github.com/shalk3)** authored `zig/patches/0066-load-prefetch.patch` (`TF_DS_LOAD_PREFETCH`, the rank cache read
  ahead of the weight loader), first as `0046` of the 4-Spark recipe in
  [pull request #20](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/20) (commit
  [`bf514ca`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/20/commits/bf514caf66de2843baaa8b4fc7af18957ffb1bfb));
  ported to this engine by Hector Isaza.
- **[SvangenStudios](https://github.com/SvangenStudios)** authored `zig/patches/0067-orphan-dsml-closer-diagnostic.patch` (a diagnostic for
  replies made only of orphan DSML closing tags), first as `0043` of the 4-Spark recipe in
  [pull request #32](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/32); ported to this engine by Hector Isaza.
- **[making](https://github.com/making)** measured the CPU temperature with the RDMA proxies pinned to Cortex-A725 cores, in
  [issue #40](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/issues/40) of the 4-Spark recipe;
  `zig/patches/0068-rdma-proxy-cpus.patch` ports that recipe's `TF_DS_RDMA_CPUS` (its `0001`, by Mia's AI Lab) to this engine, by Hector Isaza.
- **eleata** ([eleata](https://github.com/eleata)) authored the engine pin `fbbc971` and the rebase of the patch series onto it, in [#77](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/77).
- **Maciej Kowalik** ([koniaik](https://github.com/koniaik)) authored `zig/patches/0029` to `0032` (the Anthropic frontend's thinking
  budget, `clear_thinking`, mid-conversation `system` and the stream keep-alive ping), in [#53](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/53), [#71](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/71), [#72](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/72) and [#76](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/76).
- **E-Zou Shen** ([ezoushen](https://github.com/ezoushen)) authored `zig/patches/0033-graph-cap.patch` (`GRAPH_CAP`), in [#70](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/70).
- **Coinupbtc** also authored `zig/patches/0027` (the text before a reply's tool calls) and `0028` (a request's own text never becomes a
  control token), in [#44](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/44) and [#43](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/43).
- **Qingchen Yu** ([markyu0401](https://github.com/markyu0401)) authored the check that the ranks' Engram folders match before a stop, in [#64](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/64).
- **Mykhailo Tamarin** ([MykhailoTamarin](https://github.com/MykhailoTamarin)) authored the mixed-pack loader patches (originally for EAQ v1.1), in [#57](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/57).
- **Robert Wojciechowski** ([wojo](https://github.com/wojo)) authored the GLM-5.3-Flash recipe's spill tier and KV sharding that
  `zig/patches/0011` to `0022` port, the port's scripts, and `zig/patches/0023` (also his [#40](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/40)); **[BadAd84](https://github.com/BadAd84)**
  authored the spill block tier's design and checks there.
- **aaa4xu** ([aaa4xu](https://github.com/aaa4xu)) authored the indexer split's default from token 131,072, in [#35](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/35);
  **aoeu10** ([aoeu10](https://github.com/aoeu10)) the worker file-view check, in [#25](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/25); **Matthew Vandergrift**
  ([mvandergrift](https://github.com/mvandergrift)) the worker cache cleanup without bare globs, in [#19](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/19);
  **yume-arasaki** ([yume-arasaki](https://github.com/yume-arasaki)) `tools/bench.py`'s port default, in [#39](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/39);
  **sunlinhua-dotcom** ([sunlinhua-dotcom](https://github.com/sunlinhua-dotcom)) the `ABLIT=1` stock-dtype fix, in [#12](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/12).
- **[SvangenStudios](https://github.com/SvangenStudios)** authored `stop.sh`'s exit status, the prepared marker and `scripts/test_scripts.py`, and
  `tools/validate.py`'s checks and tests, in pull requests [#4](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/4) and [#5](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/5) of the 4-Spark recipe;
  **[manuel1618](https://github.com/manuel1618)** the cached prompt-token counter in `/metrics`, in [#8](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/8) there, a backport of
  the TensorFold commit `ce0d9053` by **[juliankang4](https://github.com/juliankang4)**; **[shanedertrain](https://github.com/shanedertrain)**
  diagnosed the early-rendezvous problem in [that recipe's issue #3](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/issues/3).
- **Mia's AI Lab**: this recipe's scripts, adapted from
  [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold)
  (branch `zig-engine`), with code by webzone (both PCIe links of a port as twin rails), [Alexbob0](https://github.com/Alexbob0)
  (workers by host name; `tools/end_of_turn.py`) and john (each rank's rendezvous address); `tools/anthropiccheck.py` by
  Eduardo Florencio ([eduffd](https://github.com/eduffd)), and the Hermes Agent page by Steve Darlow
  ([@kerpopule](https://github.com/kerpopule)).
- **hashd1ve** ([hashd1ve](https://github.com/hashd1ve)): the change to `model/chat_template.jinja` that writes each piece of the
  prompt out as it is made instead of adding it to one growing string, which cut rank 0's memory growth with long
  conversations ([issue #1](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/1)).
- **Mia's AI Lab**: this recipe's own engine patches, `zig/patches/0001` (a change to BertholomusAI's engine, written
  for this recipe, Apache-2.0: the prefill indexer split between the two ranks); `0002` (a second AIO ring for Engram reads) and
  `0006` (image prompt states) were retired when the pin moved to `fbbc971`, and a prompt-cache placement patch before them when the
  pin moved to `629c524`; `0037` and `0038` (the early rendezvous port; the 16-byte aligned index views); also `tools/exact.py` (token-hash replay check) and `scripts/memguard.sh`.
  The idea of splitting the indexer is drowzeys's, from the GLM-5.3-Flash recipe's design (no code of it was used).
  `0004` (`tool_choice` enforcement) is Mia's AI Lab's Zig call gate from its Flash Next CUDA engine, carried into the
  DeepSeek-V4.1 lanes; that gate is a port of the call gate in TensorFold's Python engine (`call_gate.py`), by the
  TensorFold contributors (Apache-2.0).
- **NVIDIA**: the DGX Spark and GB10 hardware, and the PyTorch container (`nvcr.io/nvidia/pytorch:26.07-py3`) the image is
  built on (CUDA, NCCL, cuBLAS; under NVIDIA's container license).

Full list, with commits: [`CREDITS.md`](CREDITS.md).
