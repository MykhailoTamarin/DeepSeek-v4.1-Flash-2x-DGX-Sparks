#!/usr/bin/env python3
"""Fixed greedy prompt determinism probe for the DeepSeek-V4.1-Flash server.

Sends the fixed greedy cases p1..p6 (including the short p4 200-word and p5 800-word prompts used by the
fixed-hash gate) repeatedly and optionally concurrently, recording the server's token_sha (falling back to a
text hash), text hash, token counts, cached tokens and draft counters. Reports per-case stability and any
differing runs. Stdlib only; no secrets printed (API key read from API_KEY or API_KEY_FILE).

Examples (run on the Spark head; not a performance benchmark, no thermal gate needed):
  python3 -I tools/determinism_probe.py --repeats 10 --cases p4,p5 --out runs/.../p4p5.json
  python3 -I tools/determinism_probe.py --repeats 5 --cases p4 --parallel 4 --out runs/.../p4-conc4.json
  python3 -I tools/determinism_probe.py --repeats 5 --cases p4 --fresh-prefix --out runs/.../p4-cold.json
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"
WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue").split()
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api_key():
    k = os.environ.get("API_KEY", "").strip()
    if k:
        return k
    path = os.environ.get("API_KEY_FILE", os.path.expanduser("~/.local/state/dsv41-tensorfold/api-key"))
    try:
        with open(path) as f:
            line = next((x.strip() for x in f if x.strip() and not x.startswith("#")), "")
        return line.split(":", 1)[1].strip() if ":" in line else line
    except OSError:
        return ""


def headers():
    h = {"Content-Type": "application/json"}
    k = api_key()
    if k:
        h["Authorization"] = "Bearer " + k
    return h


def words(n, seed=1234):
    w = WORDS
    r = random.Random(seed)
    out = []
    while len(out) < n:
        k = r.randint(6, 12)
        out += [r.choice(w) for _ in range(k)]
        out[-1] += "."
    return " ".join(out[:n])


CASES = {
    "p1": "Reply with exactly: OK",
    "p2": "Name the capital of France.",
    "p3": "What is 17 * 23? Reply with the number only.",
    "p4": words(200) + " What is the last word of the text above?",
    "p5": words(800) + " Summarize the text above in one sentence.",
    "p6": "Write a Python function def f(x): return x*2 with one test.",
}


def post(url, body, timeout):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers())
    t0 = time.monotonic()
    try:
        with OPENER.open(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    data["_seconds"] = round(time.monotonic() - t0, 3)
    return data


def ask(url, model, prompt, max_tokens, timeout):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 7,
        "chat_template_kwargs": {"enable_thinking": False},
        "thinking": {"type": "disabled"},
        "enable_thinking": False,
    }
    r = post(url, body, timeout)
    out = {"error": r.get("error")}
    if not out["error"]:
        try:
            ch = r["choices"][0]
            msg = ch.get("message") or {}
            text = (msg.get("content") or "") + (msg.get("reasoning_content") or "") + (msg.get("reasoning") or "")
            u = r.get("usage") or {}
            tf = r.get("tensorfold") or {}
            tsha = tf.get("token_sha")
            out.update({
                "token_sha": tsha if tsha else hashlib.sha256(text.encode()).hexdigest(),
                "token_sha_source": "server" if tsha else "text",
                "text_sha": hashlib.sha256(text.encode()).hexdigest(),
                "text_len": len(text),
                "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"),
                "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "drafts": tf.get("drafts"),
                "sampling": tf.get("sampling"),
                "seconds": r.get("_seconds"),
            })
        except Exception as e:  # noqa: BLE001
            out["error"] = f"unexpected reply shape: {e}"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8888"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--cases", default="p1,p2,p3,p4,p5,p6")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--parallel", type=int, default=1, help="concurrent requests per case per repeat")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--fresh-prefix", action="store_true", help="prepend a unique prefix each request (cold/cache-isolation)")
    ap.add_argument("--out")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    names = [x.strip() for x in args.cases.split(",") if x.strip()]
    bad = [n for n in names if n not in CASES]
    if bad:
        ap.error(f"unknown cases: {bad}; choose from {sorted(CASES)}")
    if args.repeats < 1 or args.parallel < 1:
        ap.error("--repeats and --parallel must be >= 1")
    results = {n: [] for n in names}
    for rep in range(1, args.repeats + 1):
        for name in names:
            prompts = []
            for w in range(args.parallel):
                p = CASES[name]
                if args.fresh_prefix:
                    p = f"[det-probe {uuid.uuid4()}]\n" + p
                prompts.append(p)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
                futs = [ex.submit(ask, url, args.model, p, args.max_tokens, args.timeout) for p in prompts]
                for w, f in enumerate(futs):
                    r = f.result()
                    r["repeat"] = rep
                    r["worker"] = w
                    results[name].append(r)
            last = results[name][-1]
            print(f"{name} rep={rep} workers={args.parallel}: " + (last["error"] if last.get("error") else
                  f"token_sha={last['token_sha'][:12]} text={last['text_len']} cached={last.get('cached_tokens')}"), flush=True)
    summary = {}
    stable = True
    for name, rows in results.items():
        ok = [r for r in rows if not r.get("error")]
        shas = sorted({r["token_sha"] for r in ok})
        text_shas = sorted({r["text_sha"] for r in ok})
        cached = sum(1 for r in ok if (r.get("cached_tokens") or 0) > 0)
        stable_case = len(shas) <= 1 and len(text_shas) <= 1 and not any(r.get("error") for r in rows)
        stable = stable and stable_case
        summary[name] = {
            "requests": len(rows), "ok": len(ok), "errors": sum(1 for r in rows if r.get("error")),
            "unique_token_sha": shas, "unique_text_sha": text_shas,
            "cached_requests": cached, "stable": stable_case,
        }
    print("\nSummary:")
    for name, s in summary.items():
        print(f"  {name}: stable={s['stable']} unique_token_sha={len(s['unique_token_sha'])} "
              f"unique_text_sha={len(s['unique_text_sha'])} errors={s['errors']} cached={s['cached_requests']}")
    out = {"schema": 1, "url": url, "model": args.model, "config": vars(args), "stable": stable,
           "summary": summary, "results": results}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0 if stable else 1


if __name__ == "__main__":
    sys.exit(main())
