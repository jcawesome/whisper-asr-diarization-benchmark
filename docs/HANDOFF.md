# HANDOFF — Path B (pyannote-MLX diarization on Apple Silicon) — COMPLETE

Path B is **done** (2026-07-05). This doc is now a historical record of the environment gotchas
in case a future session needs to re-run, re-tune, or extend it (e.g. `--cluster-threshold`
tuning, `--embedding-engine coreml`, or expanding past 5 meetings). Full results + verdict in
[`../RESULTS.md`](../RESULTS.md) and the article framing in [`ARTICLE_NOTES.md`](ARTICLE_NOTES.md).

## The mission (resolved)

Tested **Path B**: run the **pyannote-family** diarization models on the **M1 Pro GPU** via MLX
(pyannote segmentation + WeSpeaker embeddings, packaged in **Soniqo / speech-swift**), scored DER
on the same 5 AMI meetings as the FluidAudio/pyannote study:

| Engine | Mean DER (AMI, UEM+collar) | Speed |
|---|---|---|
| pyannote community-1 — **GTX 1060** | **15.4%** | 96 s/meeting |
| Soniqo (pyannote-MLX) — **M1 Pro** | 22.2% | **23 s/meeting** |
| FluidAudio Sortformer — **M1 Pro** | 34.6% | 39 s/meeting |

**Verdict: does NOT flip.** The 1060 is still most accurate. But Path B narrows the gap from 2.2×
to 1.4× while staying ~4.2× faster than the 1060, AND beats FluidAudio outright on both accuracy
(1.6×) and speed (1.7×) — same M1 Pro hardware, better model family. Practical takeaway: on Apple
Silicon, prefer pyannote-MLX (Soniqo) over FluidAudio/Sortformer regardless; but for
accuracy-critical work, the 1060 remains the right call. Full breakdown in RESULTS.md.

## How it was resolved — re-run recipe

To re-run (e.g. after tuning `--cluster-threshold` or trying `--embedding-engine coreml`):
```bash
cd vendor/speech-swift
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.bareRepository GIT_CONFIG_VALUE_0=all \
xcodebuild build -scheme speech -configuration Release -destination 'platform=macOS' \
  -skipPackagePluginValidation
cd ../.. && .venv/bin/python scripts/run_pathb_bench.py
```
The binary + its compiled metallib bundle land together in Xcode's DerivedData (path is baked
into `scripts/run_pathb_bench.py`'s `BIN` constant — update it if DerivedData gets cleared, since
the hash in the path changes per project location/state).

## Environment gotchas hit along the way (all resolved, kept for reference)

- **This Mac started with only Xcode Command Line Tools, not full Xcode.app.** `swift build`
  produced a `speech` binary that crashed at runtime: `MLX error: Failed to load the default
  metallib ... library not found`. Root cause turned out to be two-layered (see below), not
  simply "install Xcode."
- **Installing Xcode itself needs a human click.** `mas install <id>` requires an interactive
  sudo password that can't be scripted headlessly. Fix: `open macappstore://apps.apple.com/app/id497799835`
  to open the GUI App Store page, then the user clicks Get/Install themselves. Only select the
  "macOS" platform component (~9.45GB) — iOS/watchOS/tvOS/visionOS SDKs aren't needed and add
  ~29GB for nothing.
- **Xcode's license must be accepted via `sudo xcodebuild -license accept`** — also needs an
  interactive sudo password, also can't be scripted. The user ran this themselves in Terminal.
- **Even with full Xcode installed, `xcrun --find metallib` still failed.** Modern Xcode (26.x)
  no longer bundles the Metal shader compiler/linker at all — Apple split it into a separately
  downloadable **"Metal Toolchain"** component. Fix (works via `DEVELOPER_DIR` override, no sudo
  needed once Xcode itself exists): `xcodebuild -downloadComponent MetalToolchain` (~688MB).
- **The real showstopper: `swift build` (SwiftPM CLI) cannot compile MLX's Metal shaders, full
  stop — confirmed directly in mlx-swift's own README**: *"SwiftPM (command line) cannot build the
  Metal shaders so the ultimate build has to be done via Xcode."* No amount of `DEVELOPER_DIR`
  env-var tricks fixes this for `swift build` specifically — it's a hard SwiftPM/Xcode-build-system
  split, confirmed via mlx-swift-examples' own `mlx-run` wrapper script (which shells out to
  `xcodebuild -showBuildSettings` to find the binary, never `swift build`). The real fix is to
  build via `xcodebuild` instead:
  `xcodebuild build -scheme speech -configuration Release -destination 'platform=macOS'`.
- **First `xcodebuild` attempt failed anyway**: `Validate plug-in "CudaBuild" in package
  "mlx-swift"` — Xcode's build-tool-plugin sandboxing rejects mlx-swift's (irrelevant, CUDA-only)
  build plugin. Fix: add `-skipPackagePluginValidation` to the `xcodebuild` invocation.
- **The working binary + its metallib bundle end up in Xcode's DerivedData**
  (`~/Library/Developer/Xcode/DerivedData/speech-swift-<hash>/Build/Products/Release/`), a
  completely different tree from SwiftPM's own `.build/` — don't go looking for it there.
- **SPM's bare-repo cache (both project-local `.build/repositories` AND the global
  `~/Library/Caches/org.swift.swiftpm/repositories`) is blocked by this Mac's global git
  `safe.bareRepository=explicit`.** Don't change that global git config — scope the override to
  each individual `swift build`/`xcodebuild` invocation instead:
  `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.bareRepository GIT_CONFIG_VALUE_0=all <command>`.
- **The `--rttm` CLI flag's stdout is contaminated with non-RTTM preamble** ("Loading audio: ...",
  "Loaded N samples (Xs)") printed unconditionally before the RTTM lines — filter to lines
  starting with `SPEAKER ` before writing/parsing the file, or `load_rttm()` (pandas-based)
  chokes trying to parse the header text as RTTM columns.

## Environment map

- **Repo:** `~/Documents/Projects/personal/whisper-asr-diarization-benchmark`, venv `.venv`
  (python3.13). Installed: torch 2.8, whisperx 3.8.6, mlx-whisper 0.4.3, pyannote-audio 4.0.7,
  pyannote-metrics 4.1, jiwer 4.0, pandas, pyarrow, soundfile.
- **Mac:** M1 Pro 16 GB, macOS 26.5. On **WiFi** (cold model-loads are slow; warm compute fine).
  Swift 6.3.2 + Xcode CLT present. Host app = VS Code (`com.microsoft.VSCode`).
- **AMI audio (cached):** `~/FluidAudioDatasets/ami_official/sdm/<MEETING>.Mix-Headset.wav`
  for ES2004a, IS1009a, ES2004d, TS3003d, EN2002a. Get more via
  `fluidaudiocli diarization-benchmark --single-file <M> --auto-download`.
- **AMI references:** `vendor/AMI-diarization-setup/only_words/rttms/test/<M>.rttm` +
  `vendor/AMI-diarization-setup/uems/test/<M>.uem`.
- **HF token:** `~/.config/whisperx-eval/.env` (`HF_TOKEN=...`). Gated pyannote terms already
  accepted on the account.
- **ASUS** (if needed): `admin_jcawesome@192.168.68.126`, **SSH port 22** (NOT 2222 — that's the
  NAS). GTX 1060, int8-only. Wake-on-LAN: MAC `70:8b:cd:0f:30:73`, magic packet to broadcast
  ports 7 & 9 (see `scripts/` history / the WoL snippet below). Its venv: `~/asus-transcribe/.venv`.

## What already exists (reuse these)

- `bench/metrics/der.py` — `score(hyp_rttm, ref_rttm, collar=0.25, uem=<path>)` → DER/JER +
  components, with/without collar. **Always score with UEM + collar (canonical AMI).**
- `bench/runners/fa_rttm.py` — `to_rttm(fluidaudio_json, out_rttm, uri)`. Model the Soniqo
  converter on this (segments → RTTM lines).
- `scripts/run_diar_bench.py` — the FluidAudio-vs-pyannote orchestrator. **Clone its structure**
  for a Soniqo runner: per meeting → run engine → segments → RTTM → `score(...)` → parquet row.
- `scripts/diarize_rttm.py` — pyannote → RTTM (soundfile loading; `getattr(diar,'speaker_diarization',diar)`).
- `bench/telemetry/power.py` — `sample_mac()` context manager wraps a workload → energy Wh
  (needs the sudoers below).
- Saved hypotheses: `results/raw/{fa_,py_}<M>.rttm`, `results/diar_results*.parquet`.

## Path B — concrete steps

1. **Set up Soniqo / speech-swift** (the Swift diarization toolkit; MLX pyannote-seg + WeSpeaker):
   - Repo: `soniqo/speech-swift` (docs: soniqo.audio/guides/diarize). Clone into `vendor/`
     (gitignored), `swift build` (like FluidAudio — first build ~1–2 min + downloads CoreML/MLX models).
   - Find its **diarization CLI** command + output format (inspect `Sources/*/` for the command
     switch, like FluidAudio's `process`). **This is the main de-risk** — if there's no usable
     CLI, check FluidAudio's alt models or a Python MLX path; worst case document that Path B has
     no runnable entry point yet.
2. **Run it** on each cached AMI wav → capture segments + timing (RTFx) + peak mem.
3. **Convert** its segment output → RTTM (new `bench/runners/soniqo_rttm.py`, mirror `fa_rttm.py`).
4. **Score** each with `der.py` (UEM + collar) vs the AMI reference. Wrap Mac runs in
   `telemetry.power.sample_mac()` for energy.
5. **Aggregate** → `results/pathb_results.parquet` + a table. Compare mean DER & speed to the
   15.4% / 34.6% baselines.
6. **Write up:** add a "Path B" section to `RESULTS.md` + update `ARTICLE_NOTES.md` (does the
   verdict flip?). Update the `project_mlx_vs_gpu_transcription` memory. **Commit** (stay local).

## Hard-won gotchas (don't rediscover these)

- **torchcodec/libavutil is broken** in these envs (Mac + ASUS). pyannote 4.x uses it for audio I/O
  → load with `soundfile` and pass `{"waveform": tensor, "sample_rate": sr}` to the pipeline.
- **pyannote 4.x returns a `DiarizeOutput`**, not a bare `Annotation` → use
  `getattr(out, "speaker_diarization", out)` before `.write_rttm()`.
- **ASUS has no cached HF login** → pass `HF_TOKEN=...` in the env for any pyannote run there.
- **A tool's self-reported DER is not comparable** — FluidAudio said 15.1%, uniform scoring said
  25%. Re-score *everything* yourself with the same `der.py` + UEM.
- **`timeout` is not on macOS** (GNU coreutils). Use SSH `ConnectTimeout` / remote `timeout`, or
  bound loops.
- **Score without UEM inflates DER** and can unfairly penalize the noisier engine — always UEM+collar.
- **Mac on WiFi** → first model load per engine is slow; don't confuse download time with compute.

## Permissions the user must re-grant (for autonomy)

Only the Mac power sudoers is needed (Path B is Mac-only). Run in a terminal (interactive sudo):
```bash
echo 'mac ALL=(root) NOPASSWD: /usr/bin/powermetrics, /usr/bin/killall powermetrics' | sudo tee /etc/sudoers.d/benchmark-power >/dev/null && sudo chmod 440 /etc/sudoers.d/benchmark-power && echo "✅ power OK"
```
Remove when done: `sudo rm /etc/sudoers.d/benchmark-power` (agent lacks `rm` permission).

WoL snippet if the ASUS is ever needed:
```python
import socket; p=b'\xff'*6+bytes.fromhex('708bcd0f3073')*16
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.setsockopt(socket.SOL_SOCKET,socket.SO_BROADCAST,1)
[s.sendto(p,(b,port)) for b in('255.255.255.255','192.168.68.255') for port in(7,9)]
```
ASUS shutdown (sudoers `benchmark-shutdown` likely still on its disk): `ssh admin_jcawesome@192.168.68.126 'sudo -n shutdown -h +0'`.

## Definition of done — MET (2026-07-05)

`results/pathb_results.parquet` populated for 5 AMI meetings (mean 22.2% DER, 22.7s/meeting);
compared to 15.4% (pyannote/1060) and 34.6% (FluidAudio/M1); RESULTS.md + ARTICLE_NOTES.md +
`project_mlx_vs_gpu_transcription` memory updated with the verdict (doesn't flip, but narrows the
gap and beats FluidAudio outright); committed locally.
