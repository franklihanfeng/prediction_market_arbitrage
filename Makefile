PY ?= python3

.PHONY: install test sample demo fetch match report all research-sample fetch-research research llm-judge

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

# Re-runs the analysis offline on the bundled REAL sample (fetched Nov 2026).
sample:
	PYTHONPATH=src $(PY) -m pmarb.cli report --data data/sample/live --out reports/live

# Pipeline check on generated SYNTHETIC data (no network).
demo:
	PYTHONPATH=src $(PY) -m pmarb.cli demo

# Live pipeline: needs internet access to the public Kalshi and Polymarket APIs (no keys).
fetch:
	PYTHONPATH=src $(PY) -m pmarb.cli fetch

match:
	PYTHONPATH=src $(PY) -m pmarb.cli match

report:
	PYTHONPATH=src $(PY) -m pmarb.cli report

all: fetch report

# ---- research studies (see README) ----

# The four studies on the bundled sample (small; preliminary) -> reports/research_sample/
research-sample:
	PYTHONPATH=src $(PY) -m pmarb.cli research --data data/sample/live --out reports/research_sample --banner "PRELIMINARY: bundled Aug-Nov 2026 sample"

# Wider pull for the studies (internet, no keys): 2025-2026 macro markets, minute data
# around releases, fed funds futures, and an any-topic universe for Study 4.
fetch-research:
	PYTHONPATH=src $(PY) -m pmarb.cli fetch-research --start 2025-01-01 --wide

research:
	PYTHONPATH=src $(PY) -m pmarb.cli research --data data/research --out reports/research

# Study 4: needs ANTHROPIC_API_KEY and `pip install anthropic`. Dry run first to see the size.
llm-judge:
	PYTHONPATH=src $(PY) -m pmarb.cli llm-judge --data data/research --dry-run
