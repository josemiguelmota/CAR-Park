"""``make protocol`` regenerates results/protocol/ from $CARPARK_DATA (dry run only)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("make") is None, reason="make not available")
def test_make_protocol_runs_run_protocol_on_carpark_data() -> None:
    out = subprocess.run(
        ["make", "-n", "-C", str(_ROOT), "protocol", "CARPARK_DATA=/some/folder"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "scripts/run_protocol.py --db /some/folder/jerez_parking.sqlite" in out
    assert "--provisional" not in out


@pytest.mark.skipif(shutil.which("make") is None, reason="make not available")
def test_make_protocol_defaults_to_parent_data_folder() -> None:
    out = subprocess.run(
        ["make", "-n", "-C", str(_ROOT), "protocol"],
        capture_output=True, text=True, check=True, env={"PATH": "/usr/bin:/bin"},
    ).stdout
    assert "--db ../data/jerez_parking.sqlite" in out
