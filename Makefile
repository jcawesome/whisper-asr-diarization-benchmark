.PHONY: setup datasets bench report clean help
.DEFAULT_GOAL := help

VENV := .venv
PY := $(VENV)/bin/python

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup: ## Create venv + install Mac orchestrator deps (core + metrics + mac)
	python3.13 -m venv $(VENV)
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -e ".[metrics,mac]"
	@echo "Done. Copy .env.example -> .env and fill it in."

datasets: ## Fetch + normalize AMI + LibriSpeech subsets + YouTube clip
	$(PY) -m bench.datasets.prepare

bench: ## Run the full matrix (config/matrix.yaml) -> results/results.parquet
	$(PY) -m bench.cli run --config config/matrix.yaml

report: ## Render report/benchmark.qmd -> HTML (reads results.parquet only)
	cd report && quarto render benchmark.qmd

clean: ## Remove build/scratch (keeps results.parquet + datasets)
	rm -rf report/.quarto report/*_files results/_tmp results/raw
