PY ?= python3

.PHONY: install test demo fetch match backtest report all

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

# Runs the whole pipeline offline on the bundled SYNTHETIC sample (no network).
demo:
	PYTHONPATH=src $(PY) -m pmarb.cli demo

# Live pipeline: needs internet access to the public Kalshi and Polymarket APIs (no keys).
fetch:
	PYTHONPATH=src $(PY) -m pmarb.cli fetch

match:
	PYTHONPATH=src $(PY) -m pmarb.cli match

backtest:
	PYTHONPATH=src $(PY) -m pmarb.cli backtest

report:
	PYTHONPATH=src $(PY) -m pmarb.cli report

all: fetch match backtest report
