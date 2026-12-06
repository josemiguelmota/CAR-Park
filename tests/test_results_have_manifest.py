"""Every output directory under results/ must carry a complete reproducibility manifest (D-023).

This guards rule 5 ("no invented figures"): any citable output must ship with its provenance. The
test fails if a directory under ``results/`` holds an output file (``.json``/``.parquet``/``.log``)
without a ``manifest.json`` next to it, or if a manifest is missing a required field.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from carpark.eval.manifest import MANIFEST_REQUIRED_FIELDS

_RESULTS = Path(__file__).resolve().parents[1] / "results"
# The embargo/live audit logs are append-only ledgers, not generated figures: they need no manifest.
_EXEMPT_NAMES = {"embargo_access.log", "live_access.log", "manifest.json"}
_OUTPUT_SUFFIXES = {".json", ".parquet", ".log"}


def _output_dirs() -> list[Path]:
    """Directories under results/ that contain at least one non-exempt output file."""
    dirs: list[Path] = []
    if not _RESULTS.exists():
        return dirs
    for directory in sorted({p.parent for p in _RESULTS.rglob("*") if p.is_file()}):
        outputs = [
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix in _OUTPUT_SUFFIXES and p.name not in _EXEMPT_NAMES
        ]
        if outputs:
            dirs.append(directory)
    return dirs


def test_every_output_dir_has_a_complete_manifest() -> None:
    offenders: list[str] = []
    for directory in _output_dirs():
        manifest = directory / "manifest.json"
        if not manifest.is_file():
            offenders.append(f"{directory}: no manifest.json")
            continue
        data = json.loads(manifest.read_text())
        missing = [f for f in MANIFEST_REQUIRED_FIELDS if f not in data]
        if missing:
            offenders.append(f"{manifest}: missing fields {missing}")
    assert not offenders, "results/ outputs without a complete manifest:\n" + "\n".join(offenders)


def test_manifest_required_fields_are_present_in_a_fresh_manifest(tmp_path: Path) -> None:
    from carpark.eval.manifest import write_manifest

    manifest = write_manifest(
        tmp_path, database_path=None, until_utc="2026-12-19T23:00:00+00:00", until_source="test"
    )
    missing = [f for f in MANIFEST_REQUIRED_FIELDS if f not in manifest]
    assert missing == []
    assert (tmp_path / "manifest.json").is_file()


@pytest.mark.skipif(not _RESULTS.exists(), reason="results/ absent")
def test_results_dataset_manifest_exists() -> None:
    """The committed dataset figures (cadence/descriptivos) must have their manifest."""
    dataset = _RESULTS / "dataset"
    if any(dataset.glob("*.json")):
        assert (dataset / "manifest.json").is_file()
