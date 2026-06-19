# runners/

One runner per engine; all emit the **common `RunResult` schema** (`schema.py`, MAS-200).

| File | Engine | Where it runs |
|------|--------|---------------|
| `run_cuda.py` | CUDA (whisperX/CT2 + pyannote) | SSH → ASUS (MAS-197) |
| `run_mlx.py` | MLX (mlx-whisper + Soniqo path-B diarization) | Mac, local + Swift sidecar (MAS-198) |
| `run_fluidaudio.py` | FluidAudio (Sortformer diar + Parakeet ASR) | Mac, Swift sidecar (MAS-210) |
| `run_cpu.py` | CPU (whisperX + pyannote) | Mac, local — reference (MAS-199) |

`schema.py` is the contract — don't diverge per-runner; add fields there if needed.
