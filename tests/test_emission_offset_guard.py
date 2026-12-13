"""Guard test: replay and live take the emission instant from the D-030 accessor only.

Static analysis (ast, same style as the D-015 guard in ``test_no_direct_db_access.py``) of every
module under ``src/carpark/eval``, ``src/carpark/live`` and ``src/carpark/protocol``, plus
``carpark/data/cut.py`` and ``scripts/run_protocol.py`` (the cut's last step, D-032 8). It fails
if a module:

* contains a numeric literal equal to the configured offset expressed in seconds, minutes or
  milliseconds (e.g. ``90``, ``1.5``, ``90000`` for the provisional 90 s), or the provisional
  value 90 itself, which would be a hard-coded copy of the protocol parameter;
* builds a ``timedelta`` with a literal ``seconds=`` / ``milliseconds=`` argument (the only
  sub-minute offset in the study is the emission offset; grid steps and horizons are minutes);
* defines its own emission helper instead of importing the accessor.

``carpark.eval.replay`` must additionally import its emission schedule from
``carpark.data.periods``. A self-test checks the detector flags representative violations.
"""

from __future__ import annotations

import ast
from pathlib import Path

from carpark.data.periods import emission_offset

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GUARDED_DIRS = (
    _REPO_ROOT / "src" / "carpark" / "eval",
    _REPO_ROOT / "src" / "carpark" / "live",
    _REPO_ROOT / "src" / "carpark" / "protocol",  # D-032 8: the cut's last step uses the accessor
)
# Single files outside those directories that must also take the offset from the accessor.
_GUARDED_FILES = (
    _REPO_ROOT / "src" / "carpark" / "data" / "cut.py",
    _REPO_ROOT / "scripts" / "run_protocol.py",
)
_ACCESSOR_MODULE = "carpark.data.periods"
_ACCESSOR_NAMES = {"emission_offset", "emission_instant", "emission_schedule"}
_PROVISIONAL_OFFSET_S = 90  # D-030 author's proposal; listed so a stale copy is caught too.


def _forbidden_numbers() -> set[float]:
    off_s = emission_offset().total_seconds()
    values = {off_s, off_s / 60.0, off_s * 1000.0}
    values |= {float(_PROVISIONAL_OFFSET_S), _PROVISIONAL_OFFSET_S / 60.0}
    return values


def _violations(source: str, forbidden: set[float]) -> list[str]:
    tree = ast.parse(source)
    out: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not isinstance(node.value, bool)
            and float(node.value) in forbidden
        ):
            out.append(f"line {node.lineno}: numeric literal {node.value!r} equals the offset")
        if isinstance(node, ast.Call):
            func = node.func
            name = (
                func.id if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute) else ""
            )
            if name == "timedelta":
                for kw in node.keywords:
                    if kw.arg in {"seconds", "milliseconds"} and isinstance(kw.value, ast.Constant):
                        out.append(f"line {node.lineno}: timedelta({kw.arg}=<literal>)")
                if len(node.args) >= 2:  # timedelta(days, seconds, ...)
                    out.append(f"line {node.lineno}: positional timedelta seconds")
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and (
            node.name in _ACCESSOR_NAMES or "emission" in node.name.lower()
        ):
            out.append(f"line {node.lineno}: own emission helper {node.name!r}")
    return out


def _guarded_modules() -> list[Path]:
    return sorted([*(p for d in _GUARDED_DIRS for p in d.rglob("*.py")), *_GUARDED_FILES])


def test_no_hardcoded_emission_offset_in_eval_or_live() -> None:
    forbidden = _forbidden_numbers()
    problems: dict[str, list[str]] = {}
    for path in _guarded_modules():
        found = _violations(path.read_text(encoding="utf-8"), forbidden)
        if found:
            problems[str(path.relative_to(_REPO_ROOT))] = found
    assert not problems, (
        "Emission instant must come from carpark.data.periods (D-030), not a literal: "
        f"{problems}"
    )


def test_replay_imports_the_accessor() -> None:
    tree = ast.parse(
        (_REPO_ROOT / "src" / "carpark" / "eval" / "replay.py").read_text(encoding="utf-8")
    )
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == _ACCESSOR_MODULE
        for alias in node.names
    }
    assert imported & _ACCESSOR_NAMES, "replay must take emission instants from the accessor"


def test_guard_detects_violations() -> None:
    forbidden = _forbidden_numbers()
    bad = [
        "t = s + timedelta(seconds=90)",
        "OFFSET = 90",
        "t = s + timedelta(minutes=1.5)",
        "t = s + timedelta(0, 90)",
        "t = s + datetime.timedelta(milliseconds=90000)",
        "def emission_instant(s):\n    return s",
        "def my_emission_time(s):\n    return s",
    ]
    for src in bad:
        assert _violations(src, forbidden), src
    ok = "from carpark.data.periods import emission_schedule\nh = timedelta(minutes=60)\n"
    assert not _violations(ok, forbidden)
