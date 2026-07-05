"""Path B: pyannote-family diarization on the M1 GPU via Soniqo (speech-swift, MLX
segmentation + WeSpeaker) — compare against the cached baselines: pyannote/1060 = 15.4%
DER (96s/meeting), FluidAudio/M1 = 34.6% DER (39s/meeting). Fully unattended.

For each AMI meeting: run `speech diarize` twice (plain mode -> self-reported pure-inference
elapsed time; --rttm mode -> hypothesis), score with der.py against the AMI reference
(UEM + 0.25s collar, uniform scoring — never trust a tool's self-reported DER), wrap the Mac
run in telemetry.power.sample_mac() for energy. Writes results/pathb_results.parquet.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from bench.metrics.der import score
from bench.runners.soniqo_rttm import normalize_uri
from bench.telemetry.power import sample_mac

# swift build cannot compile MLX's Metal shaders (mlx-swift README: "SwiftPM (command line)
# cannot build the Metal shaders so the ultimate build has to be done via Xcode") — the
# working binary + its mlx-swift_Cmlx.bundle (compiled metallib) live in Xcode's DerivedData,
# built via: xcodebuild build -scheme speech -configuration Release -destination
# 'platform=macOS' -skipPackagePluginValidation (the last flag dodges a CudaBuild plugin
# validation failure unrelated to our macOS-only build).
BIN = str(Path.home() / "Library/Developer/Xcode/DerivedData"
          "/speech-swift-clordgvssskbbfayrisaaybosmxo/Build/Products/Release/speech")
REF_DIR = Path("vendor/AMI-diarization-setup/only_words/rttms/test")
UEM_DIR = Path("vendor/AMI-diarization-setup/uems/test")
AMI_DIR = Path.home() / "FluidAudioDatasets/ami_official/sdm"
RAW = Path("results/raw"); RAW.mkdir(parents=True, exist_ok=True)

MEETINGS = sys.argv[1:] or ["ES2004a", "IS1009a", "ES2004d", "TS3003d", "EN2002a"]

_ELAPSED_RE = re.compile(r"Diarization took ([\d.]+)s")

# MLX needs Apple's Metal toolchain (metal/metallib) to JIT its GPU kernels; this Mac's
# xcode-select still points at Command Line Tools, so scope Xcode in via env instead of
# touching the system-wide default.
_ENV = {**os.environ, "DEVELOPER_DIR": "/Applications/Xcode.app/Contents/Developer"}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, env=_ENV, **kw)


def soniqo(m: str, wav: Path, ref: Path, uem: Path) -> dict:
    rttm_path = RAW / f"soniqo_{m}.rttm"

    with sample_mac() as probe:
        t0 = time.time()
        r = run([BIN, "diarize", str(wav)])
        wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"soniqo plain run failed: {r.stderr[-2000:]}")
    m_elapsed = _ELAPSED_RE.search(r.stdout)
    cli_time = float(m_elapsed.group(1)) if m_elapsed else None

    r2 = run([BIN, "diarize", str(wav), "--rttm"])
    if r2.returncode != 0:
        raise RuntimeError(f"soniqo --rttm run failed: {r2.stderr[-2000:]}")
    speaker_lines = [l for l in r2.stdout.splitlines() if l.startswith("SPEAKER ")]
    rttm_path.write_text("\n".join(speaker_lines) + "\n")
    normalize_uri(str(rttm_path), m)

    s = score(str(rttm_path), str(ref), uem=str(uem))
    return {
        "soniqo_der": s["der"], "soniqo_der_col": s["der_collar"], "soniqo_jer": s["jer"],
        "soniqo_time": cli_time, "soniqo_wall": wall,
        "soniqo_energy_wh": probe.energy_wh, "soniqo_avg_w": probe.avg_power_w,
    }


def main():
    rows = []
    for m in MEETINGS:
        wav = AMI_DIR / f"{m}.Mix-Headset.wav"
        ref = REF_DIR / f"{m}.rttm"
        uem = UEM_DIR / f"{m}.uem"
        if not wav.exists() or not ref.exists():
            print(f"[{m}] audio or reference missing - skip", flush=True)
            continue
        try:
            row = {"meeting": m, **soniqo(m, wav, ref, uem)}
            rows.append(row)
            t = row["soniqo_time"] if row["soniqo_time"] is not None else row["soniqo_wall"]
            print(f"[{m}] Soniqo DER(collar)={row['soniqo_der_col']*100:4.1f}%  time={t:5.1f}s",
                  flush=True)
        except Exception as e:
            print(f"[{m}] ERROR: {e}", flush=True)
    if not rows:
        print("no results")
        return
    df = pd.DataFrame(rows)
    df.to_parquet("results/pathb_results.parquet")
    print("\n=== PATH B: Soniqo (pyannote-MLX, M1) ===")
    print(df.to_string(index=False))
    tcol = "soniqo_time" if df["soniqo_time"].notna().all() else "soniqo_wall"
    print(f"\nMEAN DER(collar)={df.soniqo_der_col.mean() * 100:.1f}%  "
          f"MEAN time={df[tcol].mean():.1f}s  "
          f"vs pyannote/1060=15.4% (95.7s)  vs FluidAudio/M1=34.6% (38.6s)")


if __name__ == "__main__":
    main()
