"""Compare two running endpoints without loading two models onto one GPU."""
from __future__ import annotations
import argparse
import json
import math
import os
import statistics
import time
import urllib.request
from pathlib import Path


def call(url, request, timeout, api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url.rstrip("/") + "/v1/unified",
        data=json.dumps(request, ensure_ascii=False).encode(), headers=headers)
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    return result, 1000 * (time.perf_counter() - start)


def metrics(ref, got):
    if ref["task"] != got["task"]:
        raise ValueError("task mismatch")
    a, b = ref.get("answers", {}), got.get("answers", {})
    if a.keys() != b.keys():
        raise ValueError("answer names mismatch")
    errors, same, count = [], 0, 0
    for name in a:
        if a[name].keys() != b[name].keys():
            raise ValueError(f"candidate keys mismatch: {name}")
        for key, p in a[name].items():
            q = b[name][key]
            if not math.isfinite(p) or not math.isfinite(q) or not 0 <= p <= 1 or not 0 <= q <= 1:
                raise ValueError("invalid probability")
            errors.append(abs(p - q))
        same += max(a[name], key=a[name].get) == max(b[name], key=b[name].get)
        count += 1
    def spans(result):
        return {(e["start"], e["end"], e["label"]) for e in result.get("entities", [])}
    x, y = spans(ref), spans(got)
    return errors, same, count, len(x & y), len(x), len(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--requests", default=str(Path(__file__).with_name("requests.jsonl")))
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--max-prob-error", type=float, default=0.02)
    p.add_argument("--min-top1", type=float, default=0.99)
    p.add_argument("--min-span-f1", type=float, default=0.98)
    args = p.parse_args()
    requests = [json.loads(line) for line in Path(args.requests).read_text().splitlines() if line.strip()]
    if not requests or args.repeat < 1:
        p.error("nonempty requests and positive repeat required")
    key = os.getenv("FLIDE_API_KEY")
    errors, times_a, times_b = [], [], []
    same = n = tp = nx = ny = extraction_cases = 0
    for req in requests:
        call(args.reference, req, args.timeout, key)
        call(args.candidate, req, args.timeout, key)
        for _ in range(args.repeat):
            a, ta = call(args.reference, req, args.timeout, key)
            b, tb = call(args.candidate, req, args.timeout, key)
            err, s, c, t, x, y = metrics(a, b)
            errors.extend(err)
            same += s
            n += c
            tp += t
            nx += x
            ny += y
            extraction_cases += int("entities" in a)
            times_a.append(ta)
            times_b.append(tb)
    def latency(values):
        ordered = sorted(values)
        return {"p50_ms": statistics.median(ordered),
                "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
                "serial_requests_per_s": 1000 * len(values) / sum(values)}
    report = {"requests": len(times_a), "decisions": n, "extraction_cases": extraction_cases,
              "max_probability_error": max(errors) if errors else None,
              "mean_probability_error": statistics.mean(errors) if errors else None,
              "top1_agreement": same / n if n else None,
              "span_f1_against_reference": 2 * tp / (nx + ny) if nx + ny else None,
              "span_counts": {"matched": tp, "reference": nx, "candidate": ny},
              "reference": latency(times_a), "candidate": latency(times_b)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if ((errors and max(errors) > args.max_prob_error)
        or (n and same / n < args.min_top1)
        or (nx + ny and 2 * tp / (nx + ny) < args.min_span_f1)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
