# Reproduces every table, figure and number of the paper from the database.
# CARPARK_DATA: folder containing jerez_parking.sqlite (default: ../data).
# The environment is pinned by uv.lock; `uv sync` creates .venv.
UV ?= uv
PY ?= $(UV) run python
CARPARK_DATA ?= ../data
export CARPARK_DATA
.PHONY: test test-obligatorios lint series dataset-cadence protocol seal-q6-stuck figuras evaluacion-final

test:
	$(PY) -m pytest -q

test-obligatorios:
	$(PY) -m pytest -q tests/obligatorios

lint:
	$(UV) run ruff check src tests && $(UV) run mypy src

# Cut-off t for series/cadence. Defaults to periods.yaml development_end inside the tool;
# override on the command line: `make series UNTIL=2026-12-10T00:00:00Z`.
UNTIL ?=

series:
	$(PY) -m carpark.data.build_series --db $(CARPARK_DATA)/jerez_parking.sqlite --out $(CARPARK_DATA)/series $(if $(UNTIL),--until $(UNTIL))

dataset-cadence:
	$(PY) -m carpark.eval.dataset_cadence --db $(CARPARK_DATA)/jerez_parking.sqlite --out results/dataset/cadence.json $(if $(UNTIL),--until $(UNTIL))

# Protocol values (D-033: development data only, cut at periods.yaml development_end).
protocol:
	$(PY) scripts/run_protocol.py --db $(CARPARK_DATA)/jerez_parking.sqlite

# Later seal (protocol-v1 §2, q6): per-series, per-band, per-state stuck-slot thresholds on the
# registered development cut; writes results/seals/q6_stuck/.
seal-q6-stuck:
	$(PY) -m carpark.protocol.q6_stuck --db $(CARPARK_DATA)/jerez_parking.sqlite

figuras:
	$(PY) -m carpark.eval.make_figures --results results --out figures

evaluacion-final:
	$(PY) -m carpark.eval.final --final-eval --out results/final
