"""Benchmark CLI — `bench run --config config/matrix.yaml`.

Loads the matrix, dispatches each condition to the right runner, collects RunResults,
and writes results/results.parquet. Compute lives here; the report only reads the parquet.
"""
from __future__ import annotations

from pathlib import Path
import typer
import yaml

app = typer.Typer(add_completion=False, help="ASR + diarization benchmark harness.")


@app.command()
def run(config: Path = typer.Option("config/matrix.yaml", help="Matrix config.")):
    """Run the full matrix → results/results.parquet."""
    matrix = yaml.safe_load(Path(config).read_text())
    typer.echo(f"Loaded matrix: {list(matrix.get('transcription', {}))} engines")
    # TODO(MAS-204/205): expand matrix → dispatch to bench.runners.{run_cuda,run_mlx,run_cpu}
    #   for each (engine, model, precision, dataset, clip, run_n), collect RunResult,
    #   then aggregate to results/results.parquet (pandas + pyarrow).
    raise typer.Exit(code=0)


@app.command()
def score():
    """Compute WER/CER + DER/JER over existing run outputs (Linear MAS-201/202)."""
    raise NotImplementedError("metrics pass — see bench.metrics")


if __name__ == "__main__":
    app()
