#!/usr/bin/env python3
"""Dual RTX 4090 (NVML) + CPU coretemp resident thermal safeguard.

Polls GPU temperatures via libnvidia-ml.so.1 and CPU temperatures via hwmon
(coretemp). On threshold breach, missing GPU/sensor, or runtime poll failure,
writes an atomic latch file (tripped.json) and stops managed systemd units.
Supports systemd Type=notify and WatchdogSec.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import tempfile
import time


def sd_notify(msg: str) -> None:
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        try:
            s.sendto(msg.encode("utf-8"), addr)
        except OSError:
            pass


def discover_cpu_sensors() -> list[tuple[str, pathlib.Path]]:
    out: list[tuple[str, pathlib.Path]] = []
    for hw in sorted(pathlib.Path("/sys/class/hwmon").glob("hwmon*")):
        name_p = hw / "name"
        if not name_p.exists():
            continue
        if name_p.read_text(encoding="utf-8", errors="ignore").strip() != "coretemp":
            continue
        for inp in sorted(hw.glob("temp*_input")):
            lbl_p = inp.with_name(inp.name.replace("_input", "_label"))
            lbl = lbl_p.read_text(encoding="utf-8", errors="ignore").strip() if lbl_p.exists() else inp.name
            out.append((lbl, inp))
    return out


class NvmlReader:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        if self.lib.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit_v2 failed")

    def read_gpus(self) -> list[dict]:
        cnt = ctypes.c_uint()
        if self.lib.nvmlDeviceGetCount_v2(ctypes.byref(cnt)) != 0:
            raise RuntimeError("nvmlDeviceGetCount_v2 failed")
        res: list[dict] = []
        for idx in range(cnt.value):
            dev = ctypes.c_void_p()
            if self.lib.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(dev)) != 0:
                raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({idx}) failed")
            temp = ctypes.c_uint()
            if self.lib.nvmlDeviceGetTemperature(dev, ctypes.c_uint(0), ctypes.byref(temp)) != 0:
                raise RuntimeError(f"nvmlDeviceGetTemperature({idx}) failed")
            pwr = ctypes.c_uint(0)
            self.lib.nvmlDeviceGetPowerUsage(dev, ctypes.byref(pwr))
            res.append({"index": idx, "temp_c": float(temp.value), "power_w": round(pwr.value / 1000.0, 1)})
        return res

    def close(self) -> None:
        self.lib.nvmlShutdown()


def write_trip_and_stop(state_dir: pathlib.Path, trip_file: pathlib.Path, units: list[str], reason: str, snapshot: dict) -> None:
    state_dir.mkdir(mode=0o750, parents=True, exist_ok=True)
    record = {"tripped_at": dt.datetime.now(dt.timezone.utc).isoformat(), "reason": reason, "snapshot": snapshot}
    fd, tmp = tempfile.mkstemp(dir=state_dir, prefix=".tripped-", suffix=".tmp")
    try:
        os.fchmod(fd, 0o640)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, trip_file)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"[TRIP] {reason} | snapshot={json.dumps(snapshot)}", file=sys.stderr, flush=True)
    if units:
        subprocess.run(["systemctl", "stop", "--no-block", *units], check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="NVML + coretemp resident thermal guard")
    ap.add_argument("--check", action="store_true", help="Print a single JSON reading and exit")
    ap.add_argument("--expected-gpus", type=int, default=2)
    ap.add_argument("--gpu-limit", type=float, default=88.0, help="GPU stop threshold in Celsius")
    ap.add_argument("--cpu-limit", type=float, default=90.0, help="CPU stop threshold in Celsius")
    ap.add_argument("--state-dir", default="/var/lib/rtx4090-safeguard")
    ap.add_argument("--unit", action="append", dest="units", help="Systemd unit to stop on trip (repeatable)")
    ap.add_argument("--startup-wait", type=int, default=120)
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args()

    state_dir = pathlib.Path(args.state_dir)
    trip_file = state_dir / "tripped.json"
    units = args.units or ["qwen4-llama.service"]

    if trip_file.exists():
        print(f"Safeguard latch present at {trip_file}", file=sys.stderr)
        return 78

    deadline = time.monotonic() + (0 if args.check else max(0, args.startup_wait))
    nvml: NvmlReader | None = None
    while True:
        try:
            nvml = NvmlReader()
            gpus = nvml.read_gpus()
            cpus = discover_cpu_sensors()
            if len(gpus) == args.expected_gpus and cpus:
                break
        except Exception:
            if nvml:
                try:
                    nvml.close()
                except Exception:
                    pass
                nvml = None
        if time.monotonic() >= deadline:
            if args.check:
                print(json.dumps({"ok": False, "error": "nvml/cpu sensors incomplete"}), file=sys.stderr)
                return 2
            write_trip_and_stop(state_dir, trip_file, units, "startup_sensor_timeout", {})
            return 78
        sd_notify("EXTEND_TIMEOUT_USEC=5000000\n")
        time.sleep(1.0)

    def poll() -> tuple[dict, list[str]]:
        assert nvml is not None
        gpus = nvml.read_gpus()
        cpus = discover_cpu_sensors()
        viols: list[str] = []
        if len(gpus) != args.expected_gpus:
            viols.append(f"gpu_count:{len(gpus)}!={args.expected_gpus}")
        for g in gpus:
            if g["temp_c"] >= args.gpu_limit:
                viols.append(f"overtemp:gpu{g['index']}:{g['temp_c']:.1f}C>={args.gpu_limit}C")
        cpu_max, cpu_lbl = -999.0, ""
        for lbl, p in cpus:
            t = int(p.read_text(encoding="utf-8").strip()) / 1000.0
            if t > cpu_max:
                cpu_max, cpu_lbl = t, lbl
            if t >= args.cpu_limit:
                viols.append(f"overtemp:cpu:{lbl}:{t:.1f}C>={args.cpu_limit}C")
        snap = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "gpus": gpus,
            "cpu_max_c": round(cpu_max, 2),
            "cpu_hot": cpu_lbl,
            "limits_c": {"gpu": args.gpu_limit, "cpu": args.cpu_limit},
        }
        return snap, viols

    snap, viols = poll()
    if args.check:
        snap["ok"] = not viols
        snap["violations"] = viols
        print(json.dumps(snap, indent=2))
        nvml.close()
        return 0 if not viols else 1

    if viols:
        write_trip_and_stop(state_dir, trip_file, units, ";".join(viols), snap)
        nvml.close()
        return 78

    running = True

    def _stop(_sig, _frame) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    sd_notify("READY=1\nSTATUS=Monitoring dual RTX 4090 (NVML) and CPU temperatures\n")
    print(f"[READY] Monitoring {args.expected_gpus}x GPU + CPU; initial={json.dumps(snap)}", flush=True)

    while running:
        sd_notify("WATCHDOG=1\n")
        if trip_file.exists():
            subprocess.run(["systemctl", "stop", "--no-block", *units], check=False)
            nvml.close()
            return 78
        try:
            snap, viols = poll()
        except Exception as e:
            write_trip_and_stop(state_dir, trip_file, units, f"runtime_poll_error:{e}", {})
            nvml.close()
            return 78
        if viols:
            write_trip_and_stop(state_dir, trip_file, units, ";".join(viols), snap)
            nvml.close()
            return 78
        time.sleep(args.interval)

    sd_notify("STOPPING=1\n")
    nvml.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
