#!/usr/bin/env python3
"""Reproduce the sparkDash decode and prefill benchmark cells used in README.md.

Credits:
  sparkDash by Mia's AI Lab (MiaAI-Lab) — https://github.com/MiaAI-Lab/sparkDash
  Reference commit: 1a728d0fecb86f996f4bb61d726fa2bde6fa6b0e (Apache-2.0 / MIT).
  The prompt catalog and measurement protocol in this file are reproduced from Mia's AI Lab's
  sparkDash for benchmark compatibility; the Python implementation here is original to this recipe.

Source protocol:
  - server/collectors/DecodeBench.js + src/shared/llmPrompts.js
  - server/collectors/PrefillBench.js + server/collectors/contextFill.js
  - server/collectors/LlmStreaming.js

Decode cells (README Performance table):
  Prose/code x temperature 0 / 0.7 x thinking off / on x top_k 20, concurrencies 1,2,3,4,
  5 repetitions per cell (median reported), max_tokens 400, top_p 1, streamed.
Prefill cells (README Performance table):
  sizes 4K,8K,16K,32K,64K,128K,256K; sparkDash repeats per size (3 for <=32K, 2 for <=128K,
  1 for 256K), 512 + 4096 warmups, 3x16-token overhead calibration, TTFT overhead-corrected.

Before every warmup/calibration/measured request this tool waits for BOTH Sparks' GPU
temperatures to fall to <= --max-temp-c (default 60 C) so the run is not thermally limited.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"
CREDIT = ("Benchmark protocol and prompts reproduce sparkDash by Mia's AI Lab (MiaAI-Lab), "
          "https://github.com/MiaAI-Lab/sparkDash, commit 1a728d0 (Apache-2.0 / MIT).")

# --- exact sparkDash prompt catalog (src/shared/llmPrompts.js) ---
DECODE_PROSE_PROMPT = (
    "Write a detailed step-by-step explanation of how a hash map works, "
    "including collision handling, resizing, and time complexity. Be thorough."
)
CODE_TASK_TAIL = (
    "Output only Python source. No comments, no docstrings, no markdown fences. "
    "Then add tests and the helpers this needs. Keep writing code."
)
CODE_TASKS = [
    ("binary_search", "def binary_search(nums, target) -> int: index of target in a sorted list, or -1."),
    ("merge_sort", "def merge_sort(nums) -> list: stable sort of a list of ints, returning a new list."),
    ("lru_cache", "class LRUCache: get(key) and put(key, value) with a fixed capacity, evicting the least recently used."),
    ("token_bucket", "class TokenBucket: allow(n) consumes n tokens refilled at a fixed rate, else returns False."),
]
CODE_WARMUP_PROMPT = f"warmup_noop\ndef warmup_noop(x): return x unchanged.\n{CODE_TASK_TAIL}"

# --- prefill filler (server/collectors/contextFill.js) ---
FILLER_WORDS = (
    "the of and to in is you that it he was for on are as with his they at be this have from or one had by word "
    "but not what all were we when your can said there use an each which she do how their if will up other about "
    "out many then them these so some her would make like him into time"
).split()
FILLER_STATE0 = 0x2545F491
PREFILL_GEN_MAX_TOKENS = 8
PREFILL_WARMUP_TOKENS = 512
PREFILL_WARMUP_MID_TOKENS = 4096
PREFILL_CALIBRATION_TOKENS = 16
PREFILL_CALIBRATION_SAMPLES = 3
PREFILL_MAX_OVERHEAD_CORRECTION = 0.5
PREFILL_LOW_CONFIDENCE_OVERHEAD_SHARE = 0.3
DEFAULT_PREFILL_SIZES = [4096, 8192, 16384, 32768, 65536, 131072, 262144]

DECODE_CELLS = [
    dict(id="prose_t0_off", type="prose", temperature=0.0, thinking=False,
         label="Prose, temperature 0, thinking off, top_k 20"),
    dict(id="prose_t07_on", type="prose", temperature=0.7, thinking=True,
         label="Prose, temperature 0.7, thinking on, top_k 20"),
    dict(id="code_t0_off", type="code", temperature=0.0, thinking=False,
         label="Code, temperature 0, thinking off, top_k 20"),
    dict(id="code_t07_on", type="code", temperature=0.7, thinking=True,
         label="Code, temperature 0.7, thinking on, top_k 20"),
]

# --- shared helpers ---
def js_round(x):
    return int(x + 0.5) if x >= 0 else -int(-x + 0.5)

def round2(x):
    return round(float(x) * 100.0) / 100.0

def _api_key():
    key = os.environ.get("API_KEY", "").strip()
    if key and key not in ("0", "1"):
        return key
    path = os.environ.get("API_KEY_FILE", os.path.expanduser("~/.local/state/dsv41-tensorfold/api-key"))
    try:
        with open(path) as f:
            line = next((x.strip() for x in f if x.strip() and not x.startswith("#")), "")
    except OSError:
        return ""
    return line.split(":", 1)[1].strip() if ":" in line else line

def base_url(args):
    if args.url:
        return args.url.rstrip("/")
    if os.environ.get("API_URL"):
        return os.environ["API_URL"].rstrip("/")
    port = os.environ.get("PORT")
    if not port:
        for rel in ("scripts/local.sh", ".env"):
            try:
                for line in (ROOT / rel).read_text().splitlines():
                    m = re.match(r"^\s*(?:export\s+)?PORT\s*=\s*['\"]?(\d+)", line)
                    if m:
                        port = m.group(1)
                        break
            except OSError:
                pass
            if port:
                break
    return f"http://127.0.0.1:{port or 8888}"

class Client:
    def __init__(self, url, timeout_default=360.0):
        self.url = url.rstrip("/")
        self.key = _api_key()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.timeout_default = timeout_default

    def model_id(self, explicit=None):
        if explicit:
            return explicit
        req = urllib.request.Request(self.url + "/v1/models", headers=self._auth_headers())
        try:
            with self.opener.open(req, timeout=10) as r:
                data = json.load(r)
            for m in data.get("data", []):
                if isinstance(m, dict) and m.get("id"):
                    return str(m["id"])
        except Exception:
            pass
        return DEFAULT_MODEL

    def _auth_headers(self, content_type=None, accept=None):
        h = {}
        if content_type:
            h["Content-Type"] = content_type
        if accept:
            h["Accept"] = accept
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        return h

    def post_json(self, path, body, timeout=30):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     self._auth_headers("application/json"))
        with self.opener.open(req, timeout=timeout) as r:
            return json.load(r)

    def stream_once(self, body, timeout):
        """One SSE request, measuring the same token window as sparkDash LlmStreaming.js."""
        headers = self._auth_headers("application/json", "text/event-stream")
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), headers)
        t0 = time.monotonic()
        t_first = None
        t_last = None
        t_first_content = None
        chunk_tokens = 0
        reasoning_chunks = 0
        usage_completion = None
        usage_prompt = None
        cached_prompt = 0
        server_prompt_ms = None
        server_prompt_n = None
        model = None
        finish = None
        error = None
        http_status = None
        tensorfold = None
        speculative = None
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                http_status = getattr(resp, "status", 200)
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        ev = json.loads(data)
                    except Exception:
                        continue
                    if ev.get("model"):
                        model = ev["model"]
                    if isinstance(ev.get("tensorfold"), dict):
                        tensorfold = ev["tensorfold"]
                    if isinstance(ev.get("speculative"), dict):
                        speculative = ev["speculative"]
                    usage = ev.get("usage")
                    if isinstance(usage, dict):
                        try:
                            usage_completion = int(usage.get("completion_tokens"))
                        except (TypeError, ValueError):
                            pass
                        try:
                            usage_prompt = int(usage.get("prompt_tokens"))
                        except (TypeError, ValueError):
                            pass
                        details = usage.get("prompt_tokens_details") or {}
                        c = details.get("cached_tokens") if isinstance(details, dict) else None
                        try:
                            if c is not None and int(c) > 0:
                                cached_prompt = max(cached_prompt, int(c))
                        except (TypeError, ValueError):
                            pass
                    timings = ev.get("timings")
                    if isinstance(timings, dict):
                        try:
                            ms = float(timings.get("prompt_ms"))
                            n = float(timings.get("prompt_n"))
                            if ms > 0 and n > 0:
                                server_prompt_ms, server_prompt_n = ms, n
                            cn = int(timings.get("cache_n") or 0)
                            if cn > 0:
                                cached_prompt = max(cached_prompt, cn)
                        except (TypeError, ValueError):
                            pass
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0] or {}
                    if ch.get("finish_reason"):
                        finish = ch.get("finish_reason")
                    delta = ch.get("delta") or {}
                    answer = delta.get("content") if isinstance(delta.get("content"), str) else ""
                    reasoning = ""
                    if isinstance(delta.get("reasoning"), str) and delta.get("reasoning"):
                        reasoning = delta["reasoning"]
                    elif isinstance(delta.get("reasoning_content"), str) and delta.get("reasoning_content"):
                        reasoning = delta["reasoning_content"]
                    if answer or reasoning:
                        ntok = 0
                        if answer:
                            ntok += max(1, js_round(len(answer) / 4.0))
                        if reasoning:
                            ntok += max(1, js_round(len(reasoning) / 4.0))
                        if ntok > 0:
                            now = time.monotonic()
                            if t_first is None:
                                t_first = now
                            t_last = now
                            if reasoning:
                                reasoning_chunks += 1
                            elif t_first_content is None:
                                t_first_content = now
                            chunk_tokens += ntok
        except urllib.error.HTTPError as e:
            http_status = e.code
            try:
                err_body = e.read().decode(errors="replace")[:200]
            except Exception:
                err_body = ""
            error = f"HTTP {e.code}: {err_body}"
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        end = time.monotonic()
        total_ms = (end - t0) * 1000.0
        ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else 0.0
        completion_tokens = usage_completion if (usage_completion is not None and usage_completion > 0) else chunk_tokens
        decode_tokens = max(0, completion_tokens - (1 if completion_tokens > 0 else 0))
        decode_ms = ((t_last - t_first) * 1000.0) if (t_first is not None and t_last is not None and t_last > t_first) else 0.0
        decode_tps = (decode_tokens / decode_ms * 1000.0) if decode_ms > 0 and decode_tokens > 0 else 0.0
        prompt_text = ""
        try:
            prompt_text = "\n".join(str(m.get("content") or "") for m in body.get("messages", []))
        except Exception:
            pass
        prompt_est = max(1, js_round(len(prompt_text) / 4.0)) if prompt_text else 0
        prefill_tokens = usage_prompt if (usage_prompt is not None and usage_prompt > 0) else prompt_est
        prefill_tps = (prefill_tokens / ttft_ms * 1000.0) if ttft_ms > 0 and prefill_tokens > 0 else 0.0
        return {
            "ok": error is None,
            "error": error,
            "http_status": http_status,
            "ttft_ms": round2(ttft_ms),
            "ttft_content_ms": round2(((t_first_content - t0) * 1000.0) if t_first_content is not None else 0.0) if t_first_content is not None else None,
            "reasoning_chunks": reasoning_chunks,
            "decode_ms": round2(decode_ms),
            "completion_tokens": completion_tokens,
            "decode_tokens": decode_tokens,
            "decode_tps": round2(decode_tps),
            "prefill_tokens": prefill_tokens,
            "prefill_tps": round2(prefill_tps),
            "cached_tokens": cached_prompt,
            "server_prompt_ms": server_prompt_ms,
            "server_prompt_n": server_prompt_n,
            "total_ms": round2(total_ms),
            "t0": t0, "t_first": t_first, "t_last": t_last,
            "model": model, "finish_reason": finish,
            "tensorfold": tensorfold,
            "speculative": speculative,
        }

    def _has_thinking_fields(self, body):
        if isinstance(body.get("chat_template_kwargs"), dict):
            return True
        return any(k in body for k in ("enable_thinking", "thinking", "thinking_mode", "reasoning_effort", "reasoning_budget"))

    def _strip_thinking(self, body):
        b = dict(body)
        ctk = b.get("chat_template_kwargs")
        if isinstance(ctk, dict):
            ctk = {k: v for k, v in ctk.items() if k not in ("enable_thinking", "thinking", "thinking_mode")}
            if ctk:
                b["chat_template_kwargs"] = ctk
            else:
                b.pop("chat_template_kwargs", None)
        for k in ("enable_thinking", "thinking", "thinking_mode", "reasoning_effort", "reasoning_budget"):
            b.pop(k, None)
        return b

    def _thinking_off_fallback(self, body):
        b = self._strip_thinking(body)
        b["chat_template_kwargs"] = {"enable_thinking": False, "thinking": False, "thinking_mode": "disabled"}
        b["thinking"] = {"type": "disabled"}
        b["enable_thinking"] = False
        return b

    def _thinking_off_minimal(self, body):
        b = self._strip_thinking(body)
        b["chat_template_kwargs"] = {"enable_thinking": False}
        return b

    def stream(self, body, timeout, thinking=False):
        result = self.stream_once(body, timeout)
        if (result.get("error") or "").startswith("HTTP 400") and self._has_thinking_fields(body):
            retry_body = self._strip_thinking(body) if thinking else self._thinking_off_fallback(body)
            retried = self.stream_once(retry_body, timeout)
            if not thinking and (retried.get("error") or "").startswith("HTTP 400"):
                return self.stream_once(self._thinking_off_minimal(body), timeout)
            return retried
        return result

def apply_thinking_flags(body, thinking):
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk.update({
        "enable_thinking": bool(thinking),
        "thinking": bool(thinking),
        "thinking_mode": "enabled" if thinking else "disabled",
    })
    body["chat_template_kwargs"] = ctk
    return body

def strip_fill_force_fields(body):
    b = dict(body)
    for k in ("min_tokens", "ignore_eos", "stop"):
        b.pop(k, None)
    return b

# --- temperature cooldown ---
class ThermalGate:
    def __init__(self, args):
        self.disabled = args.no_cooldown
        self.threshold = args.max_temp_c
        self.poll = args.cool_poll_s
        self.max_wait = args.max_cool_wait_s
        self.worker = self._find_worker(args.worker)
        self.waits = []

    def _candidate_worker(self, explicit):
        if explicit:
            return explicit
        if os.environ.get("WORKER"):
            return os.environ["WORKER"]
        for rel in (".env", "scripts/local.sh"):
            try:
                for line in (ROOT / rel).read_text().splitlines():
                    m = re.match(r"^\s*(?:export\s+)?WORKER\s*=\s*['\"]?([^'\"\s#]+)", line)
                    if m:
                        return m.group(1)
            except OSError:
                pass
        for cand in ("administrator@10.100.96.2", "administrator@192.168.88.57"):
            try:
                p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", cand,
                                    "nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=8)
                if p.returncode == 0 and p.stdout.strip():
                    return cand
            except Exception:
                pass
        return None

    def _find_worker(self, explicit):
        w = self._candidate_worker(explicit)
        return w

    def read(self):
        temps = {"head": None, "worker": None}
        cmd = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
            if p.returncode == 0:
                vals = [int(x.strip()) for x in p.stdout.replace(",", "\n").split() if x.strip().isdigit()]
                if vals:
                    temps["head"] = vals
        except Exception:
            pass
        if self.worker:
            try:
                p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", self.worker,
                                    "nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10)
                if p.returncode == 0:
                    vals = [int(x.strip()) for x in p.stdout.replace(",", "\n").split() if x.strip().isdigit()]
                    if vals:
                        temps["worker"] = vals
            except Exception:
                pass
        return temps

    def _fmt(self, temps):
        def f(v):
            return "/".join(str(x) for x in v) + "C" if v else "n/a"
        return f"head={f(temps.get('head'))} worker={f(temps.get('worker'))}"

    def ensure_cool(self, label):
        if self.disabled:
            return {"skipped": True}
        t_start = time.monotonic()
        last_temps = {}
        while True:
            temps = self.read()
            last_temps = temps
            vals = []
            for k in ("head", "worker"):
                if temps.get(k):
                    vals.extend(temps[k])
            if not vals:
                print(f"[cool] warning: no GPU temperature available ({label}); continuing", flush=True)
                return {"temps": temps, "warning": "no_temperature"}
            hottest = max(vals)
            if hottest <= self.threshold:
                waited = round(time.monotonic() - t_start, 1)
                if waited > 0:
                    print(f"[cool] {label}: {self._fmt(temps)} (waited {waited:.1f}s)", flush=True)
                return {"temps": temps, "waited_s": waited}
            if time.monotonic() - t_start > self.max_wait:
                raise SystemExit(f"cooldown timeout after {self.max_wait}s for {label}: {self._fmt(temps)} > {self.threshold}C")
            print(f"[cool] waiting {label}: {self._fmt(temps)} (target <= {self.threshold}C)", flush=True)
            self.waits.append({"label": label, "temps": temps, "t": time.time()})
            time.sleep(self.poll)

# --- decode benchmark ---
def decode_percentiles(values):
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    return (round2(statistics.mean(values)), round2(statistics.median(values)),
            round2(min(values)), round2(max(values)))

def decode_body(model, prompt, max_tokens, temperature, thinking, top_k, force_fill=False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None:
        body["top_k"] = top_k
    apply_thinking_flags(body, thinking)
    if force_fill:
        body["min_tokens"] = max_tokens
        body["ignore_eos"] = True
        body["stop"] = []
    return body

def decode_prompts(count, prompt_type):
    if prompt_type == "code":
        out = []
        for i in range(count):
            name, spec = CODE_TASKS[i % len(CODE_TASKS)]
            task = f"{name}\n{spec}\n{CODE_TASK_TAIL}"
            out.append(task if i < len(CODE_TASKS) else f"[stream {i + 1}]\n{task}")
        return out
    base = DECODE_PROSE_PROMPT
    if count <= 1:
        return [base]
    return [f"Request ID: decode-{i + 1}\n{base}" for i in range(count)]

def warmup_decode(client, model, prompt_type, temperature, thinking, top_k, timeout, gate):
    prompt = CODE_WARMUP_PROMPT if prompt_type == "code" else DECODE_PROSE_PROMPT
    gate.ensure_cool(f"decode warmup {prompt_type} t={temperature} thinking={thinking}")
    body = decode_body(model, prompt, 32, temperature, thinking, top_k, force_fill=False)
    try:
        client.stream(body, timeout, thinking=thinking)
    except Exception:
        pass

def run_decode_wave(client, model, prompt_type, concurrency, max_tokens, temperature, thinking, top_k, timeout):
    prompts = decode_prompts(concurrency, prompt_type)
    results = [None] * concurrency
    barrier = threading.Barrier(concurrency)

    def one(idx):
        body = decode_body(model, prompts[idx], max_tokens, temperature, thinking, top_k, force_fill=True)
        try:
            barrier.wait(timeout=30)
        except Exception:
            pass
        try:
            r = client.stream(body, timeout, thinking=thinking)
        except Exception as exc:
            results[idx] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "decode_tokens": 0, "t_first": None}
            return
        if (r.get("error") or "").startswith("HTTP 400") and any(k in body for k in ("min_tokens", "ignore_eos", "stop")):
            r = client.stream(strip_fill_force_fields(body), timeout, thinking=thinking)
        results[idx] = r

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(concurrency)]
    wall_start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_ms = (time.monotonic() - wall_start) * 1000.0
    ok = [r for r in results if r and not r.get("error") and r.get("decode_tokens", 0) > 0 and r.get("t_first") is not None]
    failed = [r for r in results if r is None or r.get("error") or r.get("decode_tokens", 0) <= 0 or r.get("t_first") is None]
    decode_tps = [r["decode_tps"] for r in ok]
    ttfts = [r["ttft_ms"] for r in ok]
    total_decode = sum(r["decode_tokens"] for r in ok)
    total_completion = sum(r["completion_tokens"] for r in ok)
    firsts = [r["t_first"] for r in ok]
    lasts = [r["t_last"] for r in ok if r.get("t_last") is not None]
    aggregate = 0.0
    if ok and firsts and lasts:
        window_ms = (max(lasts) - min(firsts)) * 1000.0
        if window_ms > 0:
            aggregate = total_decode / window_ms * 1000.0
    mean_dec, med_dec, min_dec, max_dec = decode_percentiles(decode_tps)
    mean_ttft, med_ttft, _, _ = decode_percentiles(ttfts)
    error = None
    if len(failed) == concurrency:
        error = (failed[0] or {}).get("error") or "All streams failed"
    drafted = sum((r.get("speculative") or {}).get("drafted", 0) for r in ok)
    accepted = sum((r.get("speculative") or {}).get("accepted", 0) for r in ok)
    rounds = sum((r.get("speculative") or {}).get("rounds", 0) for r in ok)
    draft = {
        "drafted": drafted,
        "accepted": accepted,
        "accepted_over_drafted": round(accepted / drafted, 4) if drafted > 0 else None,
        "rounds": rounds,
        "tokens_per_round": round(total_decode / rounds, 3) if rounds > 0 else None,
        "streams_with_speculative": sum(1 for r in ok if r.get("speculative")),
    }
    return {
        "concurrency": concurrency,
        "streams_ok": len(ok),
        "streams_failed": len(failed),
        "mean_decode_tps": mean_dec,
        "median_decode_tps": med_dec,
        "min_decode_tps": min_dec,
        "max_decode_tps": max_dec,
        "mean_ttft_ms": mean_ttft,
        "median_ttft_ms": med_ttft,
        "aggregate_decode_tps": round2(aggregate),
        "total_decode_tokens": total_decode,
        "total_completion_tokens": total_completion,
        "duration_ms": round2(wall_ms),
        "draft": draft,
        "error": error,
        "streams": [
            {k: (round2(v) if isinstance(v, float) else v) for k, v in (r or {}).items()
             if k not in ("t0", "t_first", "t_last")}
            for r in results
        ],
        "prompts": prompts,
    }

def run_decode_suite(args, client, model, gate, thermal_log):
    concurrencies = parse_int_list(args.concurrencies, [1, 2, 3, 4])
    reps = args.decode_reps
    cells = []
    for spec in DECODE_CELLS:
        if args.decode_cells and spec["id"] not in args.decode_cells:
            continue
        waves = []
        print(f"[decode] {spec['label']} ({spec['type']}, temp={spec['temperature']}, thinking={spec['thinking']}, reps={reps}, top_k={args.top_k})", flush=True)
        for rep in range(1, reps + 1):
            warmup_decode(client, model, spec["type"], spec["temperature"], spec["thinking"], args.top_k, args.timeout, gate)
            for c in concurrencies:
                cool = gate.ensure_cool(f"decode {spec['id']} rep {rep} x{c}")
                wave = run_decode_wave(client, model, spec["type"], c, args.max_tokens,
                                       spec["temperature"], spec["thinking"], args.top_k, args.timeout)
                wave["rep"] = rep
                wave["cooldown"] = cool
                waves.append(wave)
                if wave["error"]:
                    print(f"  rep {rep} x{c}: FAIL {wave['error']}", flush=True)
                else:
                    d = wave["draft"]
                    acc = f" acc={d['accepted_over_drafted']:.2f}" if d["accepted_over_drafted"] is not None else ""
                    tpr = f" tok/round={d['tokens_per_round']:.2f}" if d["tokens_per_round"] is not None else ""
                    print(f"  rep {rep} x{c}: agg={wave['aggregate_decode_tps']:.1f} each={wave['mean_decode_tps']:.1f} ttft={wave['mean_ttft_ms']:.0f}ms{acc}{tpr}", flush=True)
        medians = {}
        for c in concurrencies:
            ws = [w for w in waves if w["concurrency"] == c and not w["error"]]
            if ws:
                medians[c] = {
                    "aggregate_decode_tps": round2(statistics.median([w["aggregate_decode_tps"] for w in ws])),
                    "mean_decode_tps": round2(statistics.median([w["mean_decode_tps"] for w in ws])),
                    "mean_ttft_ms": round2(statistics.median([w["mean_ttft_ms"] for w in ws])),
                    "accepted_over_drafted": round(statistics.median([w["draft"]["accepted_over_drafted"] for w in ws if w["draft"]["accepted_over_drafted"] is not None]), 4) if any(w["draft"]["accepted_over_drafted"] is not None for w in ws) else None,
                    "tokens_per_round": round(statistics.median([w["draft"]["tokens_per_round"] for w in ws if w["draft"]["tokens_per_round"] is not None]), 3) if any(w["draft"]["tokens_per_round"] is not None for w in ws) else None,
                    "reps_ok": len(ws),
                    "reps_requested": reps,
                }
        cell = dict(spec, waves=waves, medians=medians)
        cells.append(cell)
        for c in concurrencies:
            m = medians.get(c)
            if m:
                if c == 1:
                    print(f"  MEDIAN x1: {m['aggregate_decode_tps']:.1f} (TTFT {m['mean_ttft_ms']:.0f} ms)", flush=True)
                else:
                    print(f"  MEDIAN x{c}: {m['aggregate_decode_tps']:.1f} total, {m['mean_decode_tps']:.1f} each (TTFT {m['mean_ttft_ms']:.0f} ms)", flush=True)
    return cells

def decode_markdown(cells):
    lines = ["| Decode, tok/s (aggregate, per stream, TTFT) | 1 stream | 2 streams | 3 streams | 4 streams |",
             "| --- | --- | --- | --- | --- |"]
    for cell in cells:
        vals = []
        for c in (1, 2, 3, 4):
            m = cell.get("medians", {}).get(c)
            if not m:
                vals.append("n/a")
            elif c == 1:
                vals.append(f"{m['aggregate_decode_tps']:.1f} (TTFT {m['mean_ttft_ms']:.0f} ms)")
            else:
                vals.append(f"{m['aggregate_decode_tps']:.1f} total, {m['mean_decode_tps']:.1f} each (TTFT {m['mean_ttft_ms']:.0f} ms)")
        lines.append(f"| {cell['label']} | " + " | ".join(vals) + " |")
    return "\n".join(lines)

# --- prefill benchmark ---
def filler_text(count):
    words = []
    state = FILLER_STATE0
    nw = len(FILLER_WORDS)
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        words.append(FILLER_WORDS[(state >> 8) % nw])
    return " " + " ".join(words)

def estimate_token_count(text):
    if not text:
        return 0
    return max(1, js_round(len(text) / 4.0))

def build_prefill_prompt(target_tokens, salt):
    n = max(8, js_round(float(target_tokens or 0)))
    header = f"[prefill-bench {salt}]\nIgnore the filler below. Reply with the single word OK.\n"
    footer = "\nReply OK."
    reserved = estimate_token_count(header + footer)
    fill = max(1, n - reserved)
    return header + filler_text(fill) + footer

def prefill_timeout_s(tokens):
    n = max(0, int(tokens or 0))
    return min(2_700_000, max(90_000, 60_000 + n * 8)) / 1000.0

def repeats_for_size(tokens):
    if tokens <= 32768:
        return 3
    if tokens <= 131072:
        return 2
    return 1

def prefill_body(model, prompt):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": PREFILL_GEN_MAX_TOKENS,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    apply_thinking_flags(body, False)
    return body

def rate_from_sample(sample, overhead_ms):
    spm, spn = sample.get("server_prompt_ms"), sample.get("server_prompt_n")
    if spm and spm > 0 and spn and spn > 0:
        return round2(spn / spm * 1000.0), "server", False
    computed = max(0, int(sample.get("prompt_tokens") or 0) - int(sample.get("cached_tokens") or 0))
    ttft = float(sample.get("ttft_ms") or 0)
    if ttft <= 0:
        return 0.0, "ttft", False
    if computed <= 0:
        return 0.0, "ttft", False
    overhead = max(0.0, float(overhead_ms))
    effective = max(ttft - overhead, ttft * (1.0 - PREFILL_MAX_OVERHEAD_CORRECTION))
    return round2(computed / effective * 1000.0), "ttft", overhead > ttft * PREFILL_LOW_CONFIDENCE_OVERHEAD_SHARE

def run_prefill_size(client, model, target_tokens, gate, label):
    salt = str(uuid.uuid4())
    prompt = build_prefill_prompt(target_tokens, salt)
    cool = gate.ensure_cool(label)
    timeout = prefill_timeout_s(target_tokens)
    r = client.stream(prefill_body(model, prompt), timeout, thinking=False)
    result = {
        "target_tokens": target_tokens,
        "prompt_tokens": r.get("prefill_tokens") or 0,
        "prompt_chars": len(prompt),
        "cached_tokens": r.get("cached_tokens") or 0,
        "ttft_ms": r.get("ttft_ms") or 0,
        "server_prompt_ms": r.get("server_prompt_ms"),
        "server_prompt_n": r.get("server_prompt_n"),
        "completion_tokens": r.get("completion_tokens") or 0,
        "duration_ms": r.get("total_ms") or 0,
        "model": r.get("model") or model,
        "error": r.get("error"),
        "cooldown": cool,
    }
    if not result["error"] and not (result["ttft_ms"] > 0 or (result["server_prompt_ms"] or 0) > 0):
        result["error"] = "No first token"
    return result

def run_prefill_suite(args, client, model, gate, thermal_log):
    sizes = parse_int_list(args.prefill_sizes, DEFAULT_PREFILL_SIZES)
    # sparkDash: 512 warmup, 4096 warmup, 3x16 calibration
    for label, toks in (("prefill warmup 512", PREFILL_WARMUP_TOKENS),
                        ("prefill warmup 4096", PREFILL_WARMUP_MID_TOKENS)):
        if args.no_warmup:
            break
        gate.ensure_cool(label)
        r = client.stream(prefill_body(model, build_prefill_prompt(toks, str(uuid.uuid4()))), prefill_timeout_s(toks), thinking=False)
        print(f"[prefill] {label}: ok={not r.get('error')} ttft={r.get('ttft_ms', 0):.0f}ms error={r.get('error')}", flush=True)
    ttfts = []
    if not args.no_warmup:
        for i in range(PREFILL_CALIBRATION_SAMPLES):
            gate.ensure_cool(f"prefill overhead calibration {i + 1}/{PREFILL_CALIBRATION_SAMPLES}")
            r = client.stream(prefill_body(model, build_prefill_prompt(PREFILL_CALIBRATION_TOKENS, str(uuid.uuid4()))),
                              prefill_timeout_s(PREFILL_CALIBRATION_TOKENS), thinking=False)
            if not r.get("error") and r.get("ttft_ms", 0) > 0:
                ttfts.append(r["ttft_ms"])
    overhead_ms = round2(statistics.median(ttfts)) if ttfts else 0.0
    print(f"[prefill] overhead calibration: {overhead_ms:.2f}ms from {len(ttfts)} samples", flush=True)
    rows = []
    for size in sizes:
        repeats = repeats_for_size(size)
        good = []
        last_err = None
        for rep in range(1, repeats + 1):
            sample = run_prefill_size(client, model, size, gate, f"prefill {size} rep {rep}/{repeats}")
            if sample["error"]:
                last_err = sample["error"]
                print(f"[prefill] {size} rep {rep}: FAIL {last_err}", flush=True)
                break
            tps, method, low_conf = rate_from_sample(sample, overhead_ms)
            if tps <= 0:
                last_err = "No prefill rate could be computed"
                print(f"[prefill] {size} rep {rep}: FAIL {last_err}", flush=True)
                break
            sample.update({"prefill_tps": tps, "method": method, "low_confidence": low_conf})
            good.append(sample)
            print(f"[prefill] {size} rep {rep}: prompt={sample['prompt_tokens']} ttft={sample['ttft_ms']/1000.0:.2f}s "
                  f"tps={tps:.1f} cached={sample['cached_tokens']}", flush=True)
        if not good:
            row = {"target_tokens": size, "prompt_tokens": 0, "prompt_chars": 0, "prefill_tps": 0,
                   "method": "ttft", "cached_tokens": 0, "ttft_ms": 0, "completion_tokens": 0,
                   "duration_ms": 0, "samples": 0, "samples_requested": repeats,
                   "sample_measurements": [], "low_confidence": False, "overhead_ms": overhead_ms,
                   "error": last_err or "failed"}
        else:
            good_sorted = sorted(good, key=lambda s: s["prefill_tps"])
            pick = good_sorted[(len(good_sorted) - 1) >> 1]
            notice = None
            if last_err and len(good) < repeats:
                notice = f"{len(good)} of {repeats} samples succeeded ({last_err}); later repeats were skipped"
            row = {
                "target_tokens": size,
                "prompt_tokens": pick["prompt_tokens"],
                "prompt_chars": pick["prompt_chars"],
                "prefill_tps": pick["prefill_tps"],
                "method": pick["method"],
                "cached_tokens": pick.get("cached_tokens", 0),
                "ttft_ms": pick["ttft_ms"],
                "completion_tokens": pick["completion_tokens"],
                "duration_ms": round2(sum(s["duration_ms"] for s in good)),
                "samples": len(good),
                "samples_requested": repeats,
                "sample_measurements": [
                    {k: v for k, v in s.items() if k not in ("cooldown",)} | {"cooldown": s.get("cooldown")}
                    for s in good
                ],
                "low_confidence": any(s.get("low_confidence") for s in good),
                "overhead_ms": overhead_ms,
                "notice": notice,
                "error": None,
            }
            if notice:
                print(f"[prefill] {size}: {notice}", flush=True)
        rows.append(row)
        if not row["error"]:
            print(f"[prefill] MEDIAN {size}: prompt={row['prompt_tokens']} ttft={row['ttft_ms']/1000.0:.2f}s tps={row['prefill_tps']:.1f}", flush=True)
    return {"overhead_ms": overhead_ms, "rows": rows}

def prefill_markdown(result):
    rows = result["rows"]
    labels = {4096: "4K", 8192: "8K", 16384: "16K", 32768: "32K", 65536: "64K", 131072: "128K", 262144: "256K", 300000: "300K"}
    def lbl(n):
        return labels.get(n, f"{n // 1024}K" if n % 1024 == 0 and n >= 1024 else str(n))
    lines = ["| Prefill, prompt tokens | " + " | ".join(lbl(r["target_tokens"]) for r in rows) + " |",
             "| --- | " + " | ".join("---" for _ in rows) + " |"]
    lines.append("| tok/s | " + " | ".join(f"{r['prefill_tps']:,.1f}" if not r["error"] else "failed" for r in rows) + " |")
    lines.append("| TTFT | " + " | ".join(f"{r['ttft_ms']/1000.0:.2f} s" if not r["error"] else "failed" for r in rows) + " |")
    lines.append("| Prompt tokens counted | " + " | ".join(f"{r['prompt_tokens']:,}" if not r["error"] else "-" for r in rows) + " |")
    return "\n".join(lines)

def parse_int_list(text, default):
    if not text:
        return list(default)
    out = []
    for part in str(text).split(","):
        p = part.strip().lower()
        if not p:
            continue
        mult = 1
        if p.endswith("k"):
            mult, p = 1024, p[:-1]
        elif p.endswith("m"):
            mult, p = 1048576, p[:-1]
        out.append(int(float(p) * mult))
    return out or list(default)

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="API base URL (default API_URL, PORT, scripts/local.sh, or http://127.0.0.1:8888)")
    ap.add_argument("--model", help="model id (default: discover from /v1/models)")
    ap.add_argument("--suite", choices=("all", "decode", "prefill"), default="all")
    ap.add_argument("--decode-cells", help="comma list of prose_t0_off,prose_t07_on,code_t0_off,code_t07_on (default all)")
    ap.add_argument("--concurrencies", default="1,2,3,4")
    ap.add_argument("--decode-reps", type=int, default=5, help="repetitions per cell (README sparkDash cells: 5)")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=360.0)
    ap.add_argument("--prefill-sizes", help="comma list, e.g. 4k,8k,16k,32k,64k,128k,256k (default README sizes)")
    ap.add_argument("--no-warmup", action="store_true", help="skip sparkDash warmup/overhead calibration (for quick tests)")
    ap.add_argument("--worker", help="ssh target of the second Spark (default WORKER from .env/local.sh)")
    ap.add_argument("--max-temp-c", type=int, default=60, help="cool both Sparks to <= this GPU temperature before each test (default 60)")
    ap.add_argument("--cool-poll-s", type=float, default=5.0)
    ap.add_argument("--max-cool-wait-s", type=float, default=900.0)
    ap.add_argument("--no-cooldown", action="store_true", help="skip temperature waits (not recommended on Spark)")
    ap.add_argument("--out", default="runs/sparkdash-bench.json")
    ap.add_argument("--markdown-out")
    a = ap.parse_args()
    if a.decode_cells:
        a.decode_cells = [x.strip() for x in a.decode_cells.split(",") if x.strip()]
    return a

def main():
    args = parse_args()
    client = Client(base_url(args))
    model = client.model_id(args.model)
    gate = ThermalGate(args)
    print(f"sparkDash protocol benchmark: url={client.url} model={model} worker={gate.worker} "
          f"cool_target={args.max_temp_c}C cooldown={'off' if gate.disabled else 'on'}", flush=True)
    thermal_log = []
    out = {"schema": 1, "source": "sparkDash protocol (MiaAI-Lab/sparkDash 1a728d0)",
           "credit": CREDIT,
           "url": client.url, "model": model, "worker": gate.worker, "config": vars(args),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if args.suite in ("all", "decode"):
        out["decode"] = run_decode_suite(args, client, model, gate, thermal_log)
        out["decode_markdown"] = decode_markdown(out["decode"])
    if args.suite in ("all", "prefill"):
        out["prefill"] = run_prefill_suite(args, client, model, gate, thermal_log)
        out["prefill_markdown"] = prefill_markdown(out["prefill"])
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out["cooldown_waits"] = gate.waits
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    md = ""
    if "decode_markdown" in out:
        md += "\n## Decode\n\n" + out["decode_markdown"] + "\n"
    if "prefill_markdown" in out:
        md += "\n## Prefill\n\n" + out["prefill_markdown"] + "\n"
    print(md, flush=True)
    if args.markdown_out:
        md_path = Path(args.markdown_out)
        if not md_path.is_absolute():
            md_path = ROOT / md_path
        md_path.write_text(md.lstrip() + "\n")
    print(f"wrote {out_path}", flush=True)
    # fail if any measured cell/size failed
    failed = []
    for cell in out.get("decode", []):
        for w in cell["waves"]:
            if w.get("error"):
                failed.append(f"decode {cell['id']} rep {w.get('rep')} x{w['concurrency']}: {w['error']}")
    for row in out.get("prefill", {}).get("rows", []):
        if row.get("error"):
            failed.append(f"prefill {row['target_tokens']}: {row['error']}")
    if failed:
        print("FAILURES:\n" + "\n".join(failed), file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
