#!/usr/bin/env python3
"""
Reproducible 3-tier benchmark (Short 512-tok + 67K + 196K Needle Recall)
for llama-server OpenAI-compatible endpoints (e.g. Qwen4-35B-A3B with 200K context + MTP).

Usage:
  python3 scripts/bench-qwen4-tiers.py --url http://127.0.0.1:8080 --model Qwen4-35B-A3B
  python3 scripts/bench-qwen4-tiers.py --url http://127.0.0.1:8080 --tiers short
"""

import argparse
import hashlib
import json
import urllib.request


def call_chat(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    ap.add_argument("--model", default="Qwen4-35B-A3B", help="Model name")
    ap.add_argument("--tiers", default="short,67k,196k", help="Comma-separated tiers: short,67k,196k")
    args = ap.parse_args()

    tiers = {t.strip().lower() for t in args.tiers.split(",") if t.strip()}

    # Warmup HIP Graphs
    call_chat(args.url, args.model, "hi", 16)

    chunk = (
        "The telemetry log recorded normal thermal readings across all primary "
        "sensor arrays during routine maintenance window iteration. "
    )

    if "short" in tiers:
        short_prompt = (
            "Write a detailed, production-grade C++20 thread-safe LRU cache implementation "
            "using std::shared_mutex, std::list, and std::unordered_map, including unit test "
            "examples and complexity analysis."
        )
        print("=== SHORT 512-TOK (x2) ===")
        for r in (1, 2):
            res = call_chat(args.url, args.model, short_prompt, 512)
            t = res["timings"]
            txt = res["choices"][0]["message"]["content"]
            sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
            print(
                f"Run {r}: prompt={t['prompt_n']} ({t['prompt_per_second']:.1f} t/s) | "
                f"decode={t['predicted_n']} ({t['predicted_per_second']:.2f} t/s) | "
                f"MTP={t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)} | sha={sha}"
            )

    if "67k" in tiers:
        needle = "ORION-7900XTX-CALIB-67K"
        hay = (
            "".join(f"[LOG-{i:05d}] {chunk}\n" for i in range(1200))
            + f"[CALIBRATION_MARKER_67K] The optical calibration reference ID for Station-Alpha is: {needle}.\n"
            + "".join(f"[LOG-{i:05d}] {chunk}\n" for i in range(1200, 2400))
            + "\nBased strictly on the log above, state the exact optical calibration reference ID for "
            "Station-Alpha and write a 200-word technical summary of why RDNA3 memory bandwidth "
            "optimization improves LLM decoding."
        )
        print("\n=== 67K CONTEXT + NEEDLE ===")
        res = call_chat(args.url, args.model, hay, 256)
        t = res["timings"]
        txt = res["choices"][0]["message"]["content"]
        print(
            f"67K: prompt={t['prompt_n']} ({t['prompt_per_second']:.1f} t/s, {t['prompt_ms']/1000:.2f}s) | "
            f"decode={t['predicted_n']} ({t['predicted_per_second']:.2f} t/s) | "
            f"MTP={t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)} | needle_ok={needle in txt}"
        )

    if "196k" in tiers:
        needle = "VEGA-GFX1100-196K-PASS"
        hay = (
            "".join(f"[LOG-{i:06d}] {chunk}\n" for i in range(3350))
            + f"[CALIBRATION_MARKER_196K] The optical calibration reference ID for Station-Omega is: {needle}.\n"
            + "".join(f"[LOG-{i:06d}] {chunk}\n" for i in range(3350, 6700))
            + "\nBased strictly on the log above, state the exact optical calibration reference ID for "
            "Station-Omega and write a 200-word technical explanation of HIP Graph kernel fusion."
        )
        print("\n=== 196K CONTEXT + NEEDLE ===")
        res = call_chat(args.url, args.model, hay, 256)
        t = res["timings"]
        txt = res["choices"][0]["message"]["content"]
        print(
            f"196K: prompt={t['prompt_n']} ({t['prompt_per_second']:.1f} t/s, {t['prompt_ms']/1000:.2f}s) | "
            f"decode={t['predicted_n']} ({t['predicted_per_second']:.2f} t/s) | "
            f"MTP={t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)} | needle_ok={needle in txt}"
        )


if __name__ == "__main__":
    main()
