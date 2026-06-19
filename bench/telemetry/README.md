# telemetry/

- `power.py` — sample power during runs → energy (Wh) + avg watts (Mac `powermetrics`, ASUS
  `nvidia-smi` + RAPL) — MAS-193/203
- `cost.py` — local electricity (TNB tariff) + cloud-API reference + break-even — MAS-203

Rates come from `.env` (`TNB_RM_PER_KWH`, `CLOUD_API_USD_PER_AUDIO_HOUR`, `USD_TO_MYR`).
