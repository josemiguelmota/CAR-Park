"""D-031 (2): experiment and live configurations accept only h in {15, 30, 60, 120} minutes.

The specification fixes h in {3, 6, 12, 24} steps (15, 30, 60 min and 2 h; spec §"Notación").
``run_replay`` still accepts h = 0 (alignment tests use it); the restriction lives in the
configuration layer: :func:`carpark.data.periods.validate_horizon_config`, called by every script
or CLI that takes a horizon. A static guard makes sure new scripts / live code do the same.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from carpark.data.periods import ALLOWED_HORIZONS_MIN, validate_horizon_config

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_allowed_horizons_are_the_spec_set() -> None:
    assert ALLOWED_HORIZONS_MIN == (15, 30, 60, 120)


@pytest.mark.parametrize("h", [15, 30, 60, 120])
def test_validator_accepts_the_four_horizons(h: int) -> None:
    assert validate_horizon_config(h) == h


@pytest.mark.parametrize("h", [0, 5, 45, 90, 180, -60, 240])
def test_validator_rejects_other_integers(h: int) -> None:
    with pytest.raises(ValueError, match=r"\{15, 30, 60, 120\}"):
        validate_horizon_config(h)


@pytest.mark.parametrize("h", [60.0, 15.5, "60", None, True, [60]])
def test_validator_rejects_non_integers(h: Any) -> None:
    with pytest.raises(ValueError, match="integer"):
        validate_horizon_config(h)


def test_validator_message_names_the_context() -> None:
    with pytest.raises(ValueError, match=re.escape("experiments/foo.yaml")):
        validate_horizon_config(0, source="experiments/foo.yaml")


def test_replay_smoke_cli_rejects_h0_with_clear_message(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    mod = _load_script("replay_smoke")
    with pytest.raises(SystemExit) as exc:
        mod.main(["--db", str(tmp_path / "missing.sqlite"), "--horizon-min", "0"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--horizon-min" in err and "{15, 30, 60, 120}" in err


def test_replay_smoke_default_horizon_is_valid() -> None:
    mod = _load_script("replay_smoke")
    assert mod.HORIZON_MIN in ALLOWED_HORIZONS_MIN


def test_run_protocol_cli_rejects_h0_with_clear_message(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    mod = _load_script("run_protocol")
    with pytest.raises(SystemExit) as exc:
        mod.main(["--db", str(tmp_path / "missing.sqlite"), "--n-min-horizon-min", "0"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--n-min-horizon-min" in err and "{15, 30, 60, 120}" in err


def test_run_protocol_default_horizon_is_valid() -> None:
    mod = _load_script("run_protocol")
    assert mod.N_MIN_HORIZON_MIN in ALLOWED_HORIZONS_MIN


# --------------------------------------------------------------------------------------
# Static guards: every config/CLI that carries a horizon goes through the validator.
# --------------------------------------------------------------------------------------
_HORIZON_KEY = re.compile(r"horizon", re.IGNORECASE)


def _yaml_horizon_values(node: Any, path: str = "") -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    if isinstance(node, dict):
        for k, v in node.items():
            key_path = f"{path}.{k}" if path else str(k)
            if _HORIZON_KEY.search(str(k)):
                values = v if isinstance(v, list) else [v]
                found.extend((key_path, x) for x in values)
            found.extend(_yaml_horizon_values(v, key_path))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            found.extend(_yaml_horizon_values(v, f"{path}[{i}]"))
    return found


def test_experiment_yaml_horizons_are_allowed() -> None:
    """Any ``*horizon*`` key in experiments/**/*.yaml must hold minutes in the allowed set."""
    for path in sorted((_REPO_ROOT / "experiments").rglob("*.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key, value in _yaml_horizon_values(doc):
            leaf = key.rsplit(".", 1)[-1]
            assert "_min" in leaf, (
                f"{path.name}:{key}: horizons in configs are expressed in minutes (*_min)"
            )
            validate_horizon_config(value, source=f"{path.name}:{key}")


def test_horizon_consumers_call_the_validator() -> None:
    """Scripts, experiment drivers and live code that mention a horizon must validate it."""
    roots = [
        _REPO_ROOT / "scripts",
        _REPO_ROOT / "experiments",
        _REPO_ROOT / "src" / "carpark" / "live",
    ]
    offenders: list[str] = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if _HORIZON_KEY.search(text) and "validate_horizon_config" not in text:
                offenders.append(str(path.relative_to(_REPO_ROOT)))
    assert not offenders, f"horizon used without validate_horizon_config: {offenders}"
