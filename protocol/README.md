# Registered experimental protocol (`protocol-v1`)

This directory is the public, timestamped registration of the CAR-Park experimental protocol.
It was fixed with development data only (6–18 Dec 2026) and before any prediction result of the
evaluation period existed. The registration date is the date of the git tag `protocol-v1` and of
its GitHub release.

| File | Contents |
|---|---|
| `protocol-v1.es.md` | **Binding text** of the protocol (Spanish original) |
| `protocol-v1.en.md` | Non-binding English translation; if the two differ, the Spanish text prevails |
| `protocol-v1.sha256` | SHA-256 of both texts, of every output of the definitive protocol pass in `results/protocol/`, of `experiments/calendar.yaml`, `experiments/periods.yaml` and `uv.lock` |

Check, from the repository root:

```
shasum -a 256 -c protocol/protocol-v1.sha256
```

The definitive protocol pass is reproduced with `make protocol` (needs the database at
`$CARPARK_DATA`, cut at the end of the development period).

The `protocol-v1*` files are never modified after registration. Two values are sealed later,
before 8 Jan 2027 and without looking at any CAR-Park result, by rules registered here: the
non-inferiority margin Δ_NI and the per-series stuck-slot thresholds of q6 (sensitivity analysis).
They go to `seals/`, with their own commit, manifest, fingerprint file and GitHub release.

References in double brackets (e.g. `[[D-050]]`) and paths under `reviews/` or `docs/` point to
the authors' private decision log and internal reports. They are kept for traceability only;
every rule is written out in full in the protocol text.
