"""m-4 (D-036 review): the 13 declared q2 window alternatives are reproducible from the public
script ``experiments/protocol/q2_window_alternatives.py`` (no database read here)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from carpark.protocol.horario_actividad import ALTERNATIVES_EXPLORED

_PROTOCOL = Path(__file__).resolve().parents[1] / "experiments" / "protocol"
_SCRIPT = _PROTOCOL / "q2_window_alternatives.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_q2_window_alternatives", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_script_alternatives_are_the_declared_ones() -> None:
    mod = _load()
    profile = {h: (0.0 if h < 8 else 0.01 * (1 + h % 3)) for h in range(24)}
    alts = mod._alternatives({"g": profile}, {"g": "street"}, ["g"])
    assert tuple(alts) == ALTERNATIVES_EXPLORED
    assert all(f("g") is None or len(f("g")) == 2 for f in alts.values())


def test_script_quiet_8h_matches_the_registered_method_on_a_profile() -> None:
    """Quiet hours 01-09 local give the crossing window 9-1, as the registered method does."""
    mod = _load()
    profile = {h: (0.0 if 1 <= h < 9 else 0.02) for h in range(24)}
    assert mod._alternatives({"g": profile}, {"g": "pmr"}, ["g"])["quiet_8h"]("g") == (9, 1)


def test_circular_arc_and_linear_span() -> None:
    mod = _load()
    assert mod._linear([9, 10, 21]) == (9, 22)
    assert mod._circular([22, 23, 0, 1]) == (22, 2)
    assert mod._circular(list(range(24))) == (0, 24)
    assert mod._circular([]) is None
