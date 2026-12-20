#!/usr/bin/env python3
"""Short-prompt prefill consistency harness (sparkDash prefill protocol).

Two modes:
  run      run sparkDash prefill N times against the live server (each run uses fresh UUID salts and
           the tool's built-in both-Sparks <= --max-temp-c cooldown gate), then summarize the runs.
  analyze  read one or more sparkdash_bench.py JSON files and report per-size median/mean/stdev/min/max
           of the measured prefill tok/s and TTFT, flagging cached rows and errors.

This tool does not change the server, restart it, or relax the thermal gate. To compare fresh boots,
run `run` once per boot (or pass separately recorded JSON files to `analyze`).

Stdlib only; runs on the Spark head (or against a tunneled API with --url).
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(__file__).resolve().parent / "sparkdash_bench.py"


def load_samples(paths):
    """{target_tokens: {"samples": [...], "rows": [...], "files": [...]}} from sparkdash JSON files."""
    by_size = {}
    for p in paths:
        p = Path(p)
        data = json.loads(p.read_text())
        rows = (data.get("prefill") or {}).get("rows") or []
        for row in rows:
            size = int(row.get("target_tokens") or 0)
            ent = by_size.setdefault(size, {"samples": [], "rows": [], "files": []})
            ent["files"].append(str(p))
            ent["rows"].append({"file": str(p), "row": row})
            if row.get("error"):
                continue
            samples = row.get("sample_measurements") or []
            for s in samples:
                if s.get("error"):
                    continue
                tps = float(s.get("prefill_tps") or 0.0)
                ttft = float(s.get("ttft_ms") or 0.0)
                if tps <= 0.0:
                    continue
                ent["samples"].append({
                    "file": str(p),
                    "prefill_tps": tps,
                    "ttft_ms": ttft,
                    "prompt_tokens": int(s.get("prompt_tokens") or row.get("prompt_tokens") or 0),
                    "cached_tokens": int(s.get("cached_tokens") or 0),
                    "low_confidence": bool(s.get("low_confidence")),
                })
    return by_size


def summarize(by_size):
    out = {"schema": 1, "sizes": []}
    for size in sorted(by_size):
        ent = by_size[size]
        valid = [s for s in ent["samples"] if s["cached_tokens"] == 0]
        cached = [s for s in ent["samples"] if s["cached_tokens"] > 0]
        tps = [s["prefill_tps"] for s in valid]
        ttfts = [s["ttft_ms"] for s in valid]
        errors = [r["row"].get("error") for r in ent["rows"] if r["row"].get("error")]
        row = {
            "target_tokens": size,
            "files": sorted(set(ent["files"])),
            "samples_total": len(ent["samples"]),
            "samples_uncached": len(valid),
            "cached_samples": len(cached),
            "errors": errors,
            "prompt_tokens": sorted({s["prompt_tokens"] for s in valid}),
            "prefill_tps": None,
            "ttft_ms": None,
        }
        if tps:
            med = statistics.median(tps)
            row["prefill_tps"] = {
                "median": round(med, 2),
                "mean": round(statistics.fmean(tps), 2),
                "stdev": round(statistics.stdev(tps), 2) if len(tps) > 1 else 0.0,
                "min": round(min(tps), 2),
                "max": round(max(tps), 2),
                "cv_pct": round((statistics.stdev(tps) / med * 100.0), 2) if len(tps) > 1 and med else 0.0,
            }
        if ttfts:
            row["ttft_ms"] = {
                "median": round(statistics.median(ttfts), 2),
                "min": round(min(ttfts), 2),
                "max": round(max(ttfts), 2),
            }
        out["sizes"].append(row)
    return out


def markdown(summary):
    labels = {4096: "4K", 8192: "8K", 16384: "16K", 32768: "32K", 65536: "64K", 131072: "128K", 262144: "256K"}
    lines = [
        "| Size | n (uncached) | median tok/s | mean | stdev | CV % | min / max | TTFT median (s) | cached/errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in summary["sizes"]:
        lbl = labels.get(r["target_tokens"], str(r["target_tokens"]))
        t = r["prefill_tps"]
        tt = r["ttft_ms"]
        if t:
            tps = f"{t['median']:.1f} | {t['mean']:.1f} | {t['stdev']:.1f} | {t['cv_pct']:.2f} | {t['min']:.1f} / {t['max']:.1f}"
        else:
            tps = "- | - | - | - | -"
        ttft = f"{tt['median']/1000.0:.2f}" if tt else "-"
        flags = f"{r['cached_samples']} cached / {len(r['errors'])} errors"
        lines.append(f"| {lbl} | {r['samples_uncached']} | {tps} | {ttft} | {flags} |")
    return "\n".join(lines)


def cmd_analyze(args):
    by_size = load_samples(args.files)
    if not by_size:
        print("no prefill rows found", file=sys.stderr)
        return 2
    summary = summarize(by_size)
    md = markdown(summary)
    print(md)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {args.out}")
    if args.markdown_out:
        Path(args.markdown_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown_out).write_text(md + "\n")
        print(f"wrote {args.markdown_out}")
    return 0


def cmd_run(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(1, args.runs + 1):
        out = out_dir / f"prefill-run{i}.json"
        md = out_dir / f"prefill-run{i}.md"
        cmd = [
            sys.executable, "-I", str(BENCH),
            "--suite", "prefill",
            "--prefill-sizes", args.prefill_sizes,
            "--out", str(out),
            "--markdown-out", str(md),
        ]
        if args.url:
            cmd += ["--url", args.url]
        if args.worker:
            cmd += ["--worker", args.worker]
        if args.max_temp_c is not None:
            cmd += ["--max-temp-c", str(args.max_temp_c)]
        cmd += args.bench_arg
        print(f"[run {i}/{args.runs}] {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"run {i} failed (rc={rc})", file=sys.stderr)
            return rc
        files.append(out)
    ns = argparse.Namespace(files=[str(x) for x in files], out=str(out_dir / "consistency.json"), markdown_out=str(out_dir / "consistency.md"))
    return cmd_analyze(ns)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("analyze", help="analyze existing sparkdash prefill JSON files")
    a.add_argument("files", nargs="+")
    a.add_argument("--out", help="JSON summary output")
    a.add_argument("--markdown-out", help="Markdown summary output")
    a.set_defaults(func=cmd_analyze)
    r = sub.add_parser("run", help="run sparkDash prefill N times and analyze")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--out-dir", default="runs/short-prefill-consistency")
    r.add_argument("--prefill-sizes", default="4k,8k,16k,32k,64k")
    r.add_argument("--url")
    r.add_argument("--worker")
    r.add_argument("--max-temp-c", type=int, default=60)
    r.add_argument("--bench-arg", action="append", default=[], help="extra argument passed to sparkdash_bench.py (repeatable)")
    r.set_defaults(func=cmd_run)
    args = ap.parse_args()
    if args.mode == "run" and args.runs < 1:
        ap.error("--runs must be >= 1")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
