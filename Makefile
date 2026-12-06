# Reproduces every table, figure and number of the paper from the database.
# CARPARK_DATA: folder containing jerez_parking.sqlite (default: ../data).
# The environment is pinned by uv.lock; `uv sync` creates .venv.
UV ?= uv
PY ?= $(UV) run python
CARPARK_DATA ?= ../data
export CARPARK_DATA
.PHONY: test test-obligatorios lint series dataset-cadence figuras evaluacion-final

test:
	$(PY) -m pytest -q

test-obligatorios:
	$(PY) -m pytest -q tests/obligatorios

lint:
	$(UV) run ruff check src tests && $(UV) run mypy src

series:
	$(PY) -m carpark.data.build_series --db $(CARPARK_DATA)/jerez_parking.sqlite --out $(CARPARK_DATA)/series

dataset-cadence:
	$(PY) -m carpark.eval.dataset_cadence --db $(CARPARK_DATA)/jerez_parking.sqlite --out results/dataset/cadence.json

figuras:
	$(PY) -m carpark.eval.make_figures --results results --out figures

evaluacion-final:
	$(PY) -m carpark.eval.final --final-eval --out results/final
