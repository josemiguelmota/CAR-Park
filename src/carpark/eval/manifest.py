"""Common reproducibility manifest for every output under ``results/`` (D-023, rule 5).

A single :func:`write_manifest` writes a ``manifest.json`` next to each generated output so that any
citable figure carries its provenance: the sha256 of the database and of the config files as used,
the CAR-Park commit, library and Python versions, the seeds, the PROVISIONAL parameters in use,
the cutoff (``until_utc``/``until_source``, D-016), and ``git_dirty`` (uncommitted changes
outside ``results/`` when the output was built, M1). Having one function means no generator has to
remember the format, and :mod:`tests.test_results_have_manifest` fails if any output lacks one.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

__all__ = ["MANIFEST_REQUIRED_FIELDS", "write_manifest"]

# Fields every manifest must carry (the test checks these are present, D-023).
MANIFEST_REQUIRED_FIELDS = (
    "built_utc",
    "carpark_commit",
    "database_sha256",
    "periods_yaml_sha256",
    "calendar_yaml_sha256",
    "lockfile_sha256",
    "python_version",
    "library_versions",
    "seeds",
    "provisional_params",
    "accept_provisional",
    "until_utc",
    "until_source",
)

# Libraries whose versions are recorded (best-effort; missing ones are reported as null).
_TRACKED_LIBRARIES = ("pandas", "pyarrow", "numpy", "pyyaml")


def _carpark_root() -> Path:
    """Return the CAR-Park repository root (manifest.py -> eval -> carpark -> src -> CAR-Park)."""
    return Path(__file__).resolve().parents[3]


def _sha256(path: Path | None) -> str | None:
    """Return the hex sha256 of a file, or ``None`` if it is missing."""
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    """Return the CAR-Park HEAD commit, or ``None`` if git is unavailable."""
    try:
        out = subprocess.run(
            ["git", "-C", str(_carpark_root()), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = out.stdout.strip()
    return commit or None


def _git_dirty() -> bool | None:
    """Whether the CAR-Park tree has uncommitted changes outside ``results/`` (M1, D-023).

    Tracked modifications and untracked files both count; ``results/`` is excluded because the
    generators write there. ``None`` if git is unavailable.
    """
    try:
        out = subprocess.run(
            [
                "git", "-C", str(_carpark_root()), "status", "--porcelain",
                "--untracked-files=all", "--", ".", ":(exclude)results",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(out.stdout.strip())


def _library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _TRACKED_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_manifest(
    out_dir: Path,
    *,
    database_path: Path | None,
    until_utc: str,
    until_source: str,
    seeds: Mapping[str, int] | None = None,
    provisional_params: Sequence[str] | None = None,
    accept_provisional: bool = False,
    config_path: Path | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``out_dir/manifest.json`` with the reproducibility fields (D-023); return its dict.

    ``out_dir`` is the directory holding the outputs the manifest describes. ``config_path`` is the
    experiment YAML, if any; ``seeds`` and ``provisional_params`` record non-default knobs;
    ``extra`` merges in generator-specific fields (never overriding a required one).
    """
    root = _carpark_root()
    manifest: dict[str, Any] = {
        "built_utc": datetime.now(UTC).isoformat(),
        "carpark_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "database_sha256": _sha256(database_path),
        "periods_yaml_sha256": _sha256(root / "experiments" / "periods.yaml"),
        "calendar_yaml_sha256": _sha256(root / "experiments" / "calendar.yaml"),
        "config_sha256": _sha256(config_path),
        "lockfile_sha256": _sha256(root / "uv.lock"),
        "python_version": sys.version.split()[0],
        "library_versions": _library_versions(),
        "seeds": dict(seeds) if seeds else {},
        "provisional_params": sorted(provisional_params) if provisional_params else [],
        "accept_provisional": accept_provisional,
        "until_utc": until_utc,
        "until_source": until_source,
    }
    if extra:
        for key, value in extra.items():
            if key not in manifest:  # never overwrite a required/standard field
                manifest[key] = value

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
