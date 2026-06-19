# datasets/

Fetches + normalizes the three ground-truth tiers (pinned in `config/matrix.yaml`):

- **AMI subset** (CC-BY) — meetings, transcript + RTTM → WER + DER
- **LibriSpeech test-clean** — clean single-speaker → WER
- **YouTube clip** — human captions → real-world WER (+ qualitative diarization)

All audio → 16 kHz mono WAV. References stored alongside as `.txt` + `.rttm`. Large data is
gitignored; downloaded artifacts cache to the NAS registry (`/volume3/ai-models` is models;
datasets cache under `datasets/data/`, gitignored).
