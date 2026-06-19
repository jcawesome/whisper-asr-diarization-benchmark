# Cross-machine setup

The harness runs on the **Mac** (orchestrator) and drives the **ASUS** over SSH. Models live
on a shared **NAS registry** so both machines share one cold cache.

## 1. NAS model registry (`/volume3/ai-models`)

UGOS shared folder `ai-models` on Volume 3 (the NVMe SSD), with subdirs `hf-cache/`, `mlx/`,
`coreml/`. Permissions: `jcawesome` + `hermes` = Read & Write; others = No access.
*(Already created — see Linear MAS-192.)*

## 2. Mac mount

```bash
# Finder: ⌘K → smb://192.168.68.20/ai-models → connect as jcawesome → save to Keychain
# Mounts at /Volumes/ai-models
```

⚠️ **macOS TCC:** the CLI/IDE needs **Full Disk Access** (or Files & Folders → Network
Volumes), and **VS Code must be fully quit (⌘Q) and relaunched** for it to take effect — even
if the toggle shows enabled. Symptom otherwise: `Operation not permitted` on `/Volumes/ai-models`.

Then set `HF_HOME=/Volumes/ai-models/hf-cache` in `.env`.

⚠️ **Mac is on WiFi** until the iDock C20 (wired Ethernet) arrives. Cold model-loads from the
NAS will be slow over WiFi; warm compute is unaffected. The harness logs `net_link` per run;
re-run the Mac cold-load over wired once the dock arrives.

## 3. ASUS mount (Linux CIFS — no TCC)

```bash
# /etc/fstab (or systemd .mount), credential = hermes from Infisical
//192.168.68.20/ai-models  /mnt/ai-models  cifs  credentials=/etc/cifs-ai-models,uid=...,_netdev  0 0
```

Then `export HF_HOME=/mnt/ai-models/hf-cache` in the ASUS runner env. The ASUS keeps its own
pinned Python venv (`~/asus-transcribe/.venv`); the Mac's CUDA runner only SSHes in.

## 4. MLX diarization Swift sidecars (paths A + B)

No turnkey Python pipeline exists for MLX-GPU diarization — the harness shells out to a Swift
CLI:
- **Path A — FluidAudio** (`swift run fluidaudio …`): Sortformer diarization + Parakeet ASR.
- **Path B — Soniqo / speech-swift**: pyannote-seg-3.0-mlx + WeSpeaker (model-matched to baseline).

Swift toolchain present (Swift 6.3.2 + Xcode CLT). Keep `.build/` artifacts **local** (not on
the NAS); store only the CoreML model bundles in `coreml/`.
