"""Cost model — local electricity + cloud-API reference. Linear MAS-203.

Local:  energy_wh/1000 * TNB_RM_PER_KWH
Cloud:  audio_hours * CLOUD_API_USD_PER_AUDIO_HOUR * USD_TO_MYR
Also expose break-even (audio-hours where cumulative cloud cost == local energy cost).
"""
from __future__ import annotations

import os


def local_rm(energy_wh: float) -> float:
    rate = float(os.environ.get("TNB_RM_PER_KWH", "0") or 0)
    return (energy_wh / 1000.0) * rate


def cloud_rm(audio_hours: float) -> float:
    usd = float(os.environ.get("CLOUD_API_USD_PER_AUDIO_HOUR", "0") or 0)
    fx = float(os.environ.get("USD_TO_MYR", "0") or 0)
    return audio_hours * usd * fx
