"""ASUS CUDA runner — SSH client driving a CLI on the GTX 1060 box. Linear MAS-197.

The Mac never imports torch for this; it SSHes into the ASUS, runs the pinned whisperX/CT2
pipeline (int8 large-v3 / turbo / distil / small + pyannote on cuda), and pulls back the
hypothesis + timings + power telemetry. Leaves the production HTTP service (:9009) untouched.
"""
from __future__ import annotations

import os
import subprocess

from bench.runners.schema import RunResult


def _ssh_base() -> list[str]:
    host = os.environ["ASUS_SSH_HOST"]
    user = os.environ.get("ASUS_SSH_USER", "admin_jcawesome")
    return ["ssh", "-o", "ConnectTimeout=10", f"{user}@{host}"]


def run_remote(audio_file: str, model: str, dataset: str, clip_id: str, run_n: int) -> RunResult:
    """Push audio (scp), run remote CLI, fetch result JSON. TODO(MAS-197).

    Remote emits the common schema (incl. per-stage timings + nvidia-smi power). int8 only
    (Pascal CC 6.1 — fp16/int4 unsupported). Parse stdout JSON → RunResult.
    """
    _ = _ssh_base()
    _ = subprocess  # used in real impl
    raise NotImplementedError("SSH→ASUS CLI runner — see spec §7")
