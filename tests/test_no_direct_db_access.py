"""Guard test: only carpark.data.reader may open the database (D-015, rules 2 and 3).

Static analysis (ast) of every Python module under ``src/carpark/`` and ``scripts/`` detects any
direct way to open the database outside the single permitted module ``carpark/data/reader.py``:

* ``sqlite3.connect`` / ``sqlite3.Connection`` (including import aliases and
  ``from sqlite3 import connect``);
* the external ``sqlite3`` program via ``subprocess`` (run/Popen/call/check_output/check_call) or
  ``os.system``.

The test fails the moment anyone reintroduces a direct access, so causality and the embargo cannot
be bypassed by a shortcut.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
# The ONE module allowed to open the database directly (it enforces causality and embargo).
_READER = _REPO_ROOT / "src" / "carpark" / "data" / "reader.py"
# Known legacy files pending migration to the reader (D-015). Must shrink to empty; each entry is
# a deliberate, reviewed exception, not a silent one.
# TODO(D-015): the dataset accessors the audit needs now exist on CausalReader
# (fetch_log, items, item_events, section_obs, integrity_check, publication_records,
# snapshot_records, section_metadata). The auditor (auditor-datos) migrates audit_dataset.py onto
# that API and re-validates its figures; once done, remove this entry so the guard covers it too.
_PENDING_MIGRATION = {
    _REPO_ROOT / "scripts" / "audit_dataset.py",
}
_SUBPROCESS_FUNCS = {"run", "Popen", "call", "check_output", "check_call"}


def _module_aliases(tree: ast.AST, module: str) -> set[str]:
    """Local names bound to ``module`` via ``import module`` / ``import module as x``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == module:
                    names.add(alias.asname or module)
    return names


def _sqlite_from_imports(tree: ast.AST) -> set[str]:
    """Local names bound to sqlite3.connect / sqlite3.Connection via ``from sqlite3 import ...``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
            for alias in node.names:
                if alias.name in {"connect", "Connection"}:
                    names.add(alias.asname or alias.name)
    return names


def _string_literals(call: ast.Call) -> list[str]:
    """Collect string literals among a call's args (incl. list/tuple elements and f-strings)."""
    out: list[str] = []

    def collect(node: ast.AST) -> None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
        elif isinstance(node, ast.List | ast.Tuple):
            for elt in node.elts:
                collect(elt)
        elif isinstance(node, ast.JoinedStr):
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    out.append(value.value)

    for arg in call.args:
        collect(arg)
    for kw in call.keywords:
        collect(kw.value)
    return out


def find_direct_db_access(source: str) -> list[str]:
    """Return human-readable descriptions of every direct database access in ``source``."""
    tree = ast.parse(source)
    sqlite_mods = _module_aliases(tree, "sqlite3")
    subprocess_mods = _module_aliases(tree, "subprocess")
    os_mods = _module_aliases(tree, "os")
    sqlite_names = _sqlite_from_imports(tree)
    found: list[str] = []

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in sqlite_mods
            and node.attr in {"connect", "Connection"}
        ):
            found.append(f"sqlite3.{node.attr} (line {node.lineno})")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in sqlite_names:
                found.append(f"{func.id}() imported from sqlite3 (line {node.lineno})")
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                base, attr = func.value.id, func.attr
                if (
                    base in subprocess_mods
                    and attr in _SUBPROCESS_FUNCS
                    and any("sqlite3" in s for s in _string_literals(node))
                ):
                    found.append(f"subprocess.{attr} calling sqlite3 (line {node.lineno})")
                if (
                    base in os_mods
                    and attr == "system"
                    and any("sqlite3" in s for s in _string_literals(node))
                ):
                    found.append(f"os.system calling sqlite3 (line {node.lineno})")
    return found


def _python_files() -> list[Path]:
    dirs = [_REPO_ROOT / "src" / "carpark", _REPO_ROOT / "scripts"]
    return sorted(p for d in dirs if d.exists() for p in d.rglob("*.py"))


def test_only_reader_opens_the_database() -> None:
    """No module but carpark.data.reader opens the database directly (D-015)."""
    offenders: dict[str, list[str]] = {}
    for path in _python_files():
        if path == _READER or path in _PENDING_MIGRATION:
            continue
        hits = find_direct_db_access(path.read_text(encoding="utf-8"))
        if hits:
            offenders[str(path.relative_to(_REPO_ROOT))] = hits
    assert not offenders, (
        "Direct database access outside carpark.data.reader (D-015):\n"
        + "\n".join(f"  {f}: {', '.join(h)}" for f, h in offenders.items())
    )


def test_reader_is_the_declared_exception() -> None:
    """Sanity: the detector really does flag the reader (so the guard above is meaningful)."""
    assert find_direct_db_access(_READER.read_text(encoding="utf-8"))


def test_detector_flags_every_direct_form() -> None:
    """The detector catches each forbidden form, so a reintroduced access fails the guard."""
    assert find_direct_db_access("import sqlite3\nsqlite3.connect('x')\n")
    assert find_direct_db_access("import sqlite3 as s\ns.connect('x')\n")
    assert find_direct_db_access("from sqlite3 import connect\nconnect('x')\n")
    assert find_direct_db_access("import subprocess\nsubprocess.run(['sqlite3', 'db'])\n")
    assert find_direct_db_access('import os\nos.system("sqlite3 db .dump")\n')
    assert not find_direct_db_access("from carpark.data import CausalReader\nCausalReader('x')\n")
