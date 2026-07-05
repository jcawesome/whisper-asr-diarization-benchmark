"""Soniqo `speech diarize --rttm` already emits RTTM directly — this just fixes up the URI
column to match the AMI meeting name (the CLI stamps the audio file's basename, which already
matches, but AMI wavs are named `<M>.Mix-Headset` — normalize to bare `<M>` for der.py)."""
from __future__ import annotations

from pathlib import Path


def normalize_uri(rttm_path: str, uri: str) -> str:
    lines = Path(rttm_path).read_text().splitlines()
    out = []
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        parts[1] = uri
        out.append(" ".join(parts))
    Path(rttm_path).write_text("\n".join(out) + "\n")
    return rttm_path
