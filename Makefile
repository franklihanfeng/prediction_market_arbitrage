PY ?= python3

.PHONY: install test sample demo fetch match report all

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
