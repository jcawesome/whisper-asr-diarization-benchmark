"""Standalone pyannote diarization → RTTM. Runs on either machine (GPU if available).

Usage: python diarize_rttm.py <audio.wav> <out.rttm> [uri]
Uses pyannote/speaker-diarization-community-1 (the model-matched baseline for the 1060).
Token: HF_TOKEN env, else the cached huggingface login.
"""
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline

audio, out_rttm = sys.argv[1], sys.argv[2]
uri = sys.argv[3] if len(sys.argv) > 3 else os.path.splitext(os.path.basename(audio))[0]

token = os.environ.get("HF_TOKEN", True)  # True -> use cached login
pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=token)
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
pipe.to(torch.device(dev))

# Load via soundfile (bypasses pyannote 4.x torchcodec/ffmpeg audio backend).
wav, sr = sf.read(audio, dtype="float32")
wav = wav[None, :] if wav.ndim == 1 else wav.T  # -> (channel, time)
waveform = torch.from_numpy(np.ascontiguousarray(wav))

t = time.time()
diar = pipe({"waveform": waveform, "sample_rate": sr})
elapsed = time.time() - t

# pyannote 4.x returns a DiarizeOutput wrapper; older returns a bare Annotation.
ann = getattr(diar, "speaker_diarization", diar)
ann.uri = uri
with open(out_rttm, "w") as f:
    ann.write_rttm(f)

n_spk = len(ann.labels())
print(f"DIARIZE_JSON {{\"device\": \"{dev}\", \"elapsed\": {elapsed:.3f}, "
      f"\"speakers\": {n_spk}, \"rttm\": \"{out_rttm}\"}}")
