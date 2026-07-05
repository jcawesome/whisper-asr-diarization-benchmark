"""Power sampling → energy (Wh). Linear MAS-193/203.

Mac: `sudo powermetrics` (needs the benchmark-power sudoers drop-in). ASUS: nvidia-smi power.draw
sampled remotely. Both expose avg watts + integrated Wh over the wrapped workload.
"""
from __future__ import annotations

import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

_PM_COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s+([\d.]+)\s*mW")
_PM_CPU = re.compile(r"CPU Power:\s+([\d.]+)\s*mW")
_PM_GPU = re.compile(r"GPU Power:\s+([\d.]+)\s*mW")


class _Probe:
    def __init__(self):
        self.energy_wh = 0.0
        self.avg_power_w = 0.0


def _sudo_ok() -> bool:
    return subprocess.run(["sudo", "-n", "powermetrics", "--help"],
                          capture_output=True).returncode == 0


@contextmanager
def sample_mac(interval_ms: int = 500):
    """Wrap a Mac workload; integrate powermetrics samples → Wh. No-op if sudoers missing."""
    probe = _Probe()
    if not _sudo_ok():
        yield probe
        return
    out = Path("results/_tmp"); out.mkdir(parents=True, exist_ok=True)
    log = out / "pm.txt"
    proc = subprocess.Popen(
        ["sudo", "powermetrics", "-i", str(interval_ms), "--samplers", "cpu_power"],
        stdout=open(log, "w"), stderr=subprocess.DEVNULL)
    t0 = time.time()
    try:
        yield probe
    finally:
        dt = time.time() - t0
        subprocess.run(["sudo", "killall", "powermetrics"], capture_output=True)
        proc.wait(timeout=5)
        text = log.read_text(errors="ignore")
        mw = [float(m) for m in _PM_COMBINED.findall(text)]
        if not mw:  # older/Intel: sum CPU+GPU
            cpu = [float(m) for m in _PM_CPU.findall(text)]
            gpu = [float(m) for m in _PM_GPU.findall(text)]
            mw = [c + (gpu[i] if i < len(gpu) else 0) for i, c in enumerate(cpu)]
        if mw:
            probe.avg_power_w = sum(mw) / len(mw) / 1000.0
            probe.energy_wh = probe.avg_power_w * dt / 3600.0


def asus_avg_power_w(host: str) -> float:
    """One-shot nvidia-smi power.draw sample (W) on the ASUS. For continuous, sample in the runner."""
    r = subprocess.run(
        ["ssh", host, "nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits"],
        capture_output=True, text=True)
    try:
        return float(r.stdout.strip().split("\n")[0])
    except Exception:
        return 0.0
