"""End-to-end diarization benchmark: FluidAudio (M1) vs pyannote (1060) across AMI meetings.

For each meeting: ensure audio (FluidAudio auto-download), run FluidAudio `process` (Mac) and
pyannote community-1 (ASUS GPU), score BOTH with our der.py against the AMI reference (uniform
scoring), record speed. Writes results/diar_results.parquet + prints a table. Fully unattended.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from bench.metrics.der import score
from bench.runners.fa_rttm import to_rttm

BIN = "vendor/FluidAudio/.build/arm64-apple-macosx/debug/fluidaudiocli"
REF_DIR = Path("vendor/AMI-diarization-setup/only_words/rttms/test")
AMI_DIR = Path.home() / "FluidAudioDatasets/ami_official/sdm"
ASUS = "admin_jcawesome@192.168.68.126"
RAW = Path("results/raw"); RAW.mkdir(parents=True, exist_ok=True)

MEETINGS = sys.argv[1:] or ["ES2004a", "IS1009a", "ES2004d", "TS3003d", "EN2002a"]


def hf_token() -> str:
    for line in open(os.path.expanduser("~/.config/whisperx-eval/.env")):
        if line.startswith("HF_TOKEN="):
            return line.strip().split("=", 1)[1]
    return ""


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def ensure_audio(m: str) -> Path:
    wav = AMI_DIR / f"{m}.Mix-Headset.wav"
    if not wav.exists():
        print(f"  [{m}] downloading audio via FluidAudio...", flush=True)
        run([BIN, "diarization-benchmark", "--single-file", m, "--auto-download",
             "--output", str(RAW / f"fa_bench_{m}.json")])
    return wav


def fluidaudio(m: str, wav: Path, ref: Path) -> dict:
    run([BIN, "process", str(wav), "--output", str(RAW / f"fa_proc_{m}.json")])
    d = json.loads((RAW / f"fa_proc_{m}.json").read_text())
    to_rttm(str(RAW / f"fa_proc_{m}.json"), str(RAW / f"fa_{m}.rttm"), m)
    s = score(str(RAW / f"fa_{m}.rttm"), str(ref))
    return {"fa_der": s["der"], "fa_der_col": s["der_collar"], "fa_jer": s["jer"],
            "fa_time": d["processingTimeSeconds"], "dur": d["durationSeconds"]}


def pyannote(m: str, wav: Path, ref: Path, tok: str) -> dict:
    run(["scp", "-q", str(wav), f"{ASUS}:/tmp/{m}.wav"])
    r = run(["ssh", ASUS, f"cd ~/asus-transcribe && HF_TOKEN='{tok}' .venv/bin/python "
             f"/tmp/diarize_rttm.py /tmp/{m}.wav /tmp/py_{m}.rttm {m}"])
    line = next((l for l in r.stdout.splitlines() if l.startswith("DIARIZE_JSON")), None)
    t = json.loads(line[len("DIARIZE_JSON "):])["elapsed"] if line else None
    run(["scp", "-q", f"{ASUS}:/tmp/py_{m}.rttm", str(RAW / f"py_{m}.rttm")])
    s = score(str(RAW / f"py_{m}.rttm"), str(ref))
    return {"py_der": s["der"], "py_der_col": s["der_collar"], "py_jer": s["jer"], "py_time": t}


def main():
    tok = hf_token()
    rows = []
    for m in MEETINGS:
        ref = REF_DIR / f"{m}.rttm"
        if not ref.exists():
            print(f"[{m}] no reference — skip", flush=True); continue
        try:
            wav = ensure_audio(m)
            if not wav.exists():
                print(f"[{m}] audio missing — skip", flush=True); continue
            row = {"meeting": m, **fluidaudio(m, wav, ref), **pyannote(m, wav, ref, tok)}
            rows.append(row)
            print(f"[{m}] FA DER={row['fa_der']*100:4.1f}% ({row['fa_time']:4.1f}s)  "
                  f"PY DER={row['py_der']*100:4.1f}% ({row['py_time']:4.1f}s)", flush=True)
        except Exception as e:
            print(f"[{m}] ERROR: {e}", flush=True)
    if not rows:
        print("no results"); return
    df = pd.DataFrame(rows)
    df.to_parquet("results/diar_results.parquet")
    print("\n=== DIARIZATION BENCHMARK (AMI, uniform der.py scoring) ===")
    print(df.to_string(index=False))
    print(f"\nMEANS  FA: DER={df.fa_der.mean()*100:.1f}% time={df.fa_time.mean():.1f}s  |  "
          f"PY: DER={df.py_der.mean()*100:.1f}% time={df.py_time.mean():.1f}s  |  "
          f"speedup={df.py_time.mean()/df.fa_time.mean():.1f}x")


if __name__ == "__main__":
    main()
