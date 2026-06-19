"""Power sampling → energy (Wh). Linear MAS-193/203.

Mac: `powermetrics` (cpu_power + gpu_power, needs sudo). ASUS: `nvidia-smi --query-gpu=power.draw`
+ CPU RAPL. Sample during a run, integrate to Wh, return avg watts too.
"""
from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def sample(host: str):
    """Context manager: start sampler, yield, stop → expose .energy_wh / .avg_power_w.

    TODO(MAS-193/203): spawn the platform sampler, integrate samples on exit.
    """
    class _Probe:
        energy_wh = 0.0
        avg_power_w = 0.0
    probe = _Probe()
    # start sampler ...
    yield probe
    # stop + integrate ...
