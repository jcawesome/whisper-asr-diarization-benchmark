"""ASUS CUDA runner — SSH client driving gpu_stage1.py on the GTX 1060. Linear MAS-197.

Reuses the MAS-187 spike tool (~/asus-transcribe/gpu_stage1.py) which runs the pinned
whisperX/CT2 int8 + pyannote-cuda pipeline and prints `BENCH_JSON {...}`. The Mac scps the
clip over, runs it, parses BENCH_JSON → RunResult. int8 only (Pascal CC 6.1).
"""
from __future__ import annotations

import json
import os
import subprocess

from bench.runners.schema import RunResult, StageTimings

REMOTE = "asus-transcribe"


def _host() -> str:
    user = os.environ.get("ASUS_SSH_USER", "admin_jcawesome")
    host = os.environ.get("ASUS_SSH_HOST", "192.168.68.126")
    return f"{user}@{host}"


def run(audio_file: str, model: str = "large-v3", precision: str = "int8",
        dataset: str = "adhoc", clip_id: str = "clip", run_n: int = 1) -> RunResult:
    """scp clip → ASUS, run gpu_stage1.py, parse BENCH_JSON → RunResult."""
    host = _host()
    remote_wav = f"/tmp/bench_{clip_id}.wav"
    subprocess.run(["scp", "-q", audio_file, f"{host}:{remote_wav}"], check=True)

    cmd = (f"cd ~/{REMOTE} && .venv/bin/python gpu_stage1.py "
           f"--audio {remote_wav} --compute-type {precision} --align-device cuda")
    out = subprocess.run(["ssh", host, cmd], capture_output=True, text=True, check=True)

    line = next(l for l in out.stdout.splitlines() if l.startswith("BENCH_JSON "))
    b = json.loads(line[len("BENCH_JSON "):])
    t = b.get("timings", {})

    return RunResult(
        engine="cuda", stage="transcription+diarization", model=model, precision=precision,
        dataset=dataset, clip_id=clip_id, run_n=run_n,
        audio_seconds=b["duration"], wall_clock=b["wall_clock"], rtf=b["rtf"],
        timings=StageTimings(load=t.get("load_asr", 0.0), transcribe=t.get("transcribe", 0.0),
                             align=t.get("align", 0.0), diarize=t.get("diarize", 0.0)),
        peak_mem_mib=b.get("peak_vram_mib", 0.0),
    )


if __name__ == "__main__":
    import sys
    clip = sys.argv[1]
    clip_id = sys.argv[2] if len(sys.argv) > 2 else "clip"
    r = run(clip, clip_id=clip_id)
    print(f"\nCUDA 1060: RTF={r.rtf:.3f} wall={r.wall_clock:.1f}s diarize={r.timings.diarize:.1f}s "
          f"transcribe={r.timings.transcribe:.1f}s peakVRAM={r.peak_mem_mib:.0f}MiB")
