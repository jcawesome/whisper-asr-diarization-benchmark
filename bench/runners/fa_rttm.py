"""Convert FluidAudio `process` JSON output → RTTM (for DER scoring)."""
from __future__ import annotations

import json
from pathlib import Path


def to_rttm(json_path: str, out_rttm: str, uri: str) -> str:
    d = json.loads(Path(json_path).read_text())
    segs = d["segments"] if isinstance(d, dict) else d
    with open(out_rttm, "w") as f:
        for s in segs:
            start = float(s["startTimeSeconds"])
            dur = float(s["endTimeSeconds"]) - start
            if dur <= 0:
                continue
            f.write(f"SPEAKER {uri} 1 {start:.3f} {dur:.3f} <NA> <NA> {s['speakerId']} <NA> <NA>\n")
    return out_rttm
