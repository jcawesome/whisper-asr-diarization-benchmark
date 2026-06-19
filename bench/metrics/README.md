# metrics/

- `wer.py` — WER + CER (`jiwer` + Whisper text normalizer) — MAS-201
- `der.py` — DER + JER (`pyannote.metrics`, ±collar) — MAS-202

Metrics read run-output hypotheses + dataset references and write accuracy fields back onto the
matching `RunResult` rows in `results.parquet`.
