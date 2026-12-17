#!/usr/bin/env python3
"""Boot-time host tuning for a dual RTX 4090 inference server.

Applies:
  1. P-core scaling_governor=performance (default: cpu0-7).
  2. NVML persistence mode, per-GPU power limit, and per-GPU P0 clock offsets
     from /etc/rtx4090-oc.conf (defaults to 450W / Core +0 / Mem +0).
  3. Optional NVIDIA MSI IRQ pinning per PCIe BDF.
  4. Optional sequential 8 MiB page-cache warmup for CPU-resident model shards
     (e.g. Qwen4 Engram Shard 2 and mmproj-F16.gguf).

Environment overrides:
  RTX4090_OC_CONF=/etc/rtx4090-oc.conf
  RTX4090_PCORES=0-7
  RTX4090_IRQ_MAP="0000:02:00.0=0-3,0000:84:00.0=4-7"
  RTX4090_WARMUP_FILES="/path/to/shard2.gguf:/path/to/mmproj-F16.gguf"
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import re
import time


class ClockOffset(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("type", ctypes.c_uint),
        ("pstate", ctypes.c_uint),
        ("clockOffsetMHz", ctypes.c_int),
        ("minClockOffsetMHz", ctypes.c_int),
        ("maxClockOffsetMHz", ctypes.c_int),
    ]


def parse_cpu_range(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def load_conf(conf_path: pathlib.Path) -> dict[str, int]:
    cfg: dict[str, int] = {
        "GPU0_POWER_LIMIT_W": 450,
        "GPU0_CORE_OFFSET_MHZ": 0,
        "GPU0_MEM_OFFSET_MHZ": 0,
        "GPU1_POWER_LIMIT_W": 450,
        "GPU1_CORE_OFFSET_MHZ": 0,
        "GPU1_MEM_OFFSET_MHZ": 0,
    }
    if conf_path.exists():
        for line in conf_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = int(v.strip())
    return cfg


def tune_pcores(cpu_ids: list[int]) -> int:
    ok = 0
    for cpu_id in cpu_ids:
        gov = pathlib.Path(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_governor")
        if gov.exists():
            try:
                gov.write_text("performance\n", encoding="utf-8")
                ok += 1
            except OSError:
                pass
    return ok


def tune_gpu_irqs(irq_map: dict[str, str]) -> dict[str, str]:
    pinned: dict[str, str] = {}
    if not irq_map:
        return pinned
    txt = pathlib.Path("/proc/interrupts").read_text(encoding="utf-8", errors="ignore")
    for line in txt.splitlines():
        for bdf, cpus in irq_map.items():
            if bdf in line and "nvidia" in line.lower():
                m = re.match(r"^\s*(\d+):", line)
                if m:
                    aff = pathlib.Path(f"/proc/irq/{m.group(1)}/smp_affinity_list")
                    if aff.exists():
                        try:
                            aff.write_text(cpus + "\n", encoding="utf-8")
                            pinned[bdf] = f"irq{m.group(1)}->{cpus}"
                        except OSError:
                            pass
    return pinned


def tune_nvml(cfg: dict[str, int]) -> list[str]:
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    for _ in range(30):
        if nvml.nvmlInit_v2() == 0:
            break
        time.sleep(1.0)
    else:
        raise RuntimeError("nvmlInit_v2 failed after 30s")
    applied: list[str] = []
    try:
        cnt = ctypes.c_uint()
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(cnt)) != 0:
            raise RuntimeError("nvmlDeviceGetCount_v2 failed")
        for idx in range(cnt.value):
            pl = cfg.get(f"GPU{idx}_POWER_LIMIT_W", 450)
            core = cfg.get(f"GPU{idx}_CORE_OFFSET_MHZ", 0)
            mem = cfg.get(f"GPU{idx}_MEM_OFFSET_MHZ", 0)
            dev = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(dev)) != 0:
                raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({idx}) failed")
            nvml.nvmlDeviceSetPersistenceMode(dev, ctypes.c_uint(1))
            if nvml.nvmlDeviceSetPowerManagementLimit(dev, ctypes.c_uint(pl * 1000)) != 0:
                raise RuntimeError(f"nvmlDeviceSetPowerManagementLimit({idx}, {pl}W) failed")
            for ctype, val in [(0, core), (2, mem)]:
                co = ClockOffset()
                co.version = ctypes.sizeof(co) | (1 << 24)
                co.type = ctype
                co.pstate = 0
                co.clockOffsetMHz = int(val)
                if nvml.nvmlDeviceSetClockOffsets(dev, ctypes.byref(co)) != 0:
                    raise RuntimeError(f"nvmlDeviceSetClockOffsets({idx}, type={ctype}, {val}) failed")
            applied.append(f"gpu{idx}:PL={pl}W,C={core:+d},M={mem:+d}")
    finally:
        nvml.nvmlShutdown()
    return applied


def warmup_models(paths: list[pathlib.Path]) -> int:
    total = 0
    buf = bytearray(8 * 1024 * 1024)
    for p in paths:
        if p.exists():
            with p.open("rb") as f:
                while n := f.readinto(buf):
                    total += n
    return total


def main() -> int:
    conf_path = pathlib.Path(os.environ.get("RTX4090_OC_CONF", "/etc/rtx4090-oc.conf"))
    pcore_spec = os.environ.get("RTX4090_PCORES", "0-7")
    irq_spec = os.environ.get("RTX4090_IRQ_MAP", "")
    warmup_spec = os.environ.get("RTX4090_WARMUP_FILES", "")

    irq_map: dict[str, str] = {}
    for entry in irq_spec.split(","):
        entry = entry.strip()
        if "=" in entry:
            bdf, cpus = entry.split("=", 1)
            irq_map[bdf.strip()] = cpus.strip()

    warmup_paths = [pathlib.Path(x.strip()) for x in warmup_spec.split(":") if x.strip()]

    pcores = tune_pcores(parse_cpu_range(pcore_spec))
    gpus = tune_nvml(load_conf(conf_path))
    irqs = tune_gpu_irqs(irq_map)
    warmed_mib = warmup_models(warmup_paths) / (1024 * 1024)
    print(
        f"rtx4090-host-tune: pcores={pcores} gpus={gpus} irqs={irqs} warmed={warmed_mib:.1f}MiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
