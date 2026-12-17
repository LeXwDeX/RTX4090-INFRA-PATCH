#!/usr/bin/env python3
"""In-memory lossy (VP8) & lossless (VP8L) WebP verification probe for llama-server.

Generates two synthetic 128x128 solid-color WebP images via ffmpeg in memory
(no temporary files written) and sends them to /v1/chat/completions to verify
that mtmd's ffmpeg/ffprobe WebP decoding path works end-to-end.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request


def make_webp(color: str, lossless: bool) -> bytes:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s=128x128:d=0.04",
        "-frames:v", "1", "-c:v", "libwebp",
    ]
    if lossless:
        cmd += ["-lossless", "1"]
    cmd += ["-f", "webp", "pipe:1"]
    raw = subprocess.check_output(cmd)
    if raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        raise RuntimeError(f"Unexpected WebP header: {raw[:12]!r}")
    return raw


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify llama-server WebP image decoding")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--timeout", type=int, default=30)
    args = ap.parse_args()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    endpoint = f"{args.url.rstrip('/')}/v1/chat/completions"
    ok = True

    for label, color, lossless in [("webp_lossy", "red", False), ("webp_lossless", "blue", True)]:
        raw = make_webp(color, lossless)
        fourcc = raw[12:16].decode("ascii", "replace")
        payload = {
            "model": args.model,
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 16,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/webp;base64," + base64.b64encode(raw).decode()}},
                    {"type": "text", "text": "Reply with one English word: what solid color is this image?"},
                ],
            }],
        }
        req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with opener.open(req, timeout=args.timeout) as resp:
                body = json.loads(resp.read().decode())
            dt = time.monotonic() - t0
            content = (body["choices"][0]["message"].get("content") or "").strip()
            matched = color.lower() in content.lower()
            print(f"{label}: HTTP 200 bytes={len(raw)} fourcc={fourcc!r} dt={dt:.2f}s content={content!r} match={matched}")
            if not matched:
                ok = False
        except urllib.error.HTTPError as e:
            err_body = e.read().decode(errors="replace")[:300]
            print(f"{label}: HTTP {e.code} body={err_body}", file=sys.stderr)
            ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
