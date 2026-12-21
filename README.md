# CAR-Park

**Cold-start, quality-aware adaptive model selection for parking availability prediction, with
calibration and abstention.** Evaluated on municipal parking data from Jerez de la Frontera
(Spain): 3 on-street sections, 11 accessible (PMR) locations and 9 underground car parks,
published every 5 minutes.

> Work in progress. This repository accompanies a manuscript in preparation; the experimental
> protocol is registered in [`protocol/`](protocol/) before any evaluation results are produced.

## Layout

| Path | Contents |
|---|---|
| `src/carpark/` | data access (causal), quality detectors, degradation benchmark, predictors, selector, calibration, abstention, evaluation, live prediction |
| `tests/` | unit tests; `tests/obligatorios/` holds the mandatory leakage/determinism/embargo tests |
| `experiments/` | experiment configurations |
| `results/` | metrics and manifests (data hash, config hash, commit) |
| `figures/` | every table, figure and number used in the paper (`make figuras`) |
| `protocol/` | registered experimental protocol and SHA-256 sums |
| `live-hashes/` | daily hashes of the live predictions (made before the outcomes were observed) |

## Reproducing

Python 3.11 (pinned in `.python-version`) and the locked environment:

```
uv sync --frozen --extra perf --extra perf-timesfm --extra models
```

On macOS, LightGBM needs the OpenMP runtime from Homebrew (`brew install libomp`; the
registered version is 23.1.8). torch ships its own OpenMP runtime: if torch is imported before
LightGBM trains in the same process, LightGBM must run single-threaded (`n_jobs=1`), or the
process crashes.

```
export CARPARK_DATA=/path/to/folder/with/jerez_parking.sqlite
make test
make protocol   # regenerates results/protocol/ (development data only)
make figuras
```

Data availability: TBD (pending the data provider's redistribution terms).

## Licence

MIT (see `LICENSE`).
