# HANDOFF — Path B (pyannote-MLX diarization on Apple Silicon)

Self-contained context for a fresh agent session to run **Path B** independently. Read this +
[`ARTICLE_NOTES.md`](ARTICLE_NOTES.md) + [`../RESULTS.md`](../RESULTS.md) and you have everything.

## The mission

Test **Path B**: run the **pyannote-family** diarization models on the **M1 Pro GPU** via MLX/CoreML
(`pyannote-segmentation-3.0-mlx` + WeSpeaker embeddings, packaged in **Soniqo / speech-swift**),
score DER on the same 5 AMI meetings, and compare to the results we already have:

| Engine (done) | Mean DER (AMI, UEM+collar) | Speed |
|---|---|---|
| pyannote community-1 — **GTX 1060** | **15.4%** | 96 s/meeting |
| FluidAudio Sortformer — **M1** | 34.6% | 39 s/meeting |
| **pyannote-MLX (Soniqo) — M1** | **← THIS IS PATH B** | ? |

**The question that could flip the verdict:** does running *pyannote's own models* on the M1 GPU
give **~pyannote accuracy (≈15%) at MLX speed**? If yes → Apple Silicon wins outright and the
blog conclusion reverses. If it's slow or inaccurate → the 1060 verdict stands. Either way it's
the sequel the article is set up for.

## Current state (2026-07-05)

- **Diarization study COMPLETE** for FluidAudio (M1) vs pyannote (1060) — see RESULTS.md. Verdict:
  1060/pyannote 2.2× more accurate; FluidAudio 2.5× faster but erratic (20–56% DER).
- Repo is **git `main`, local only (unpushed)** — stay local until the study is done.
- **ASUS is powered OFF.** Path B is **Mac-only** and does NOT need it (pyannote-1060 results are
  already cached). Only wake the ASUS if you want to re-run/expand pyannote.
- **Path B is BLOCKED on a missing Metal toolchain — de-risk is DONE, this is the only gap.**
  Everything up to "run the benchmark" is finished and ready to fire in one command:
  - Soniqo (`soniqo/speech-swift`) cloned into `vendor/speech-swift` (gitignored). Its CLI is
    `speech diarize <wav> [--rttm]` — pyannote is the **default** engine (segmentation MLX +
    WeSpeaker MLX embeddings), exactly Path B. No custom converter needed for RTTM — the CLI
    emits RTTM natively with `--rttm`; `bench/runners/soniqo_rttm.py::normalize_uri` just fixes
    the URI column to the bare meeting id.
  - Built successfully: `vendor/speech-swift/.build/arm64-apple-macosx/release/speech` (release
    build, ~15 min, `swift build --product speech -c release`). **Gotcha:** SPM's internal bare-repo
    cache is blocked by this Mac's global git `safe.bareRepository=explicit` — do NOT change that
    global git config; scope the override to the single build invocation instead:
    `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.bareRepository GIT_CONFIG_VALUE_0=all swift build ...`
  - **The blocker:** running `speech diarize` fails at runtime —
    `MLX error: Failed to load the default metallib ... library not found` — because MLX JIT-compiles
    its Metal shaders at build/first-run time via `xcrun metal`/`metallib`, and **this Mac only has
    Xcode Command Line Tools installed, not full Xcode.app** (confirmed: `mdfind` finds no
    `com.apple.dt.Xcode` bundle anywhere; `xcodebuild -downloadComponent MetalToolchain` refuses
    with "requires Xcode, but active developer directory is a command line tools instance").
    Soniqo's segmentation model is **hardcoded to MLX** (`Sources/SpeechVAD/Segmentation.swift`
    imports `MLX`/`MLXNN` directly) — the `--embedding-engine coreml` flag only swaps the WeSpeaker
    stage, not segmentation, so there is no way to dodge Metal for the pyannote engine in this
    toolkit. This is a hard environment gap, not a code problem.
  - **Fix in progress:** installing full Xcode (App Id `497799835`, ~2.35 GB per the App Store API,
    macOS 26.2+ required, this Mac is 26.5.1 — compatible) via the App Store. `mas install 497799835`
    (via `brew install mas`) is already authenticated to the right Apple ID but **requires an
    interactive sudo password** — cannot be scripted headlessly. Opened
    `macappstore://apps.apple.com/app/id497799835` for a one-click GUI install instead (no sudo
    needed that way). **As of this write-up the user was away from the laptop and couldn't click
    Install** — so this is paused, not abandoned.
  - **Definition of "unblocked":** `/Applications/Xcode.app` exists. Then:
    ```bash
    sudo xcode-select -s /Applications/Xcode.app   # only if xcode-select still points at CLT
    xcrun --find metal                              # should now resolve
    cd vendor/speech-swift && GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.bareRepository \
      GIT_CONFIG_VALUE_0=all swift build --product speech -c release   # relink, ~1 min once cached
    cd ../.. && .venv/bin/python scripts/run_pathb_bench.py             # the whole benchmark, one shot
    ```
  - `scripts/run_pathb_bench.py` is written, syntax-checked, and ready — it runs all 5 AMI meetings
    through `speech diarize` (twice each: once plain-text mode to capture the CLI's self-reported
    pure-inference "Diarization took Xs" line, once `--rttm` for the hypothesis), scores each with
    `der.py` (UEM + collar — **never trust the CLI's own `--score-against` DER**, same gotcha as
    FluidAudio), wraps in `telemetry.power.sample_mac()`, and writes `results/pathb_results.parquet`.
    Nothing else needs to be written — just run it once Metal works.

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

## Definition of done

`results/pathb_results.parquet` populated for ≥5 AMI meetings; Soniqo mean DER (UEM+collar) +
speed measured and compared to 15.4% (pyannote/1060) and 34.6% (FluidAudio/M1); RESULTS.md +
ARTICLE_NOTES.md updated with whether the verdict flips; committed locally.
