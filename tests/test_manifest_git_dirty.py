"""``git_dirty`` in the D-023 manifest (M1 of the reproducibility audit)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from carpark.eval import manifest as manifest_mod


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    (root / "src.py").write_text("x = 1\n")
    (root / "results" / "a.json").write_text("{}\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init")
    monkeypatch.setattr(manifest_mod, "_carpark_root", lambda: root)
    return root


def _dirty(tmp_path: Path) -> object:
    out = manifest_mod.write_manifest(
        tmp_path / "out", database_path=None, until_utc="2026-12-18T23:00:00+00:00",
        until_source="test",
    )
    return out["git_dirty"]


def test_clean_tree_is_not_dirty(repo: Path, tmp_path: Path) -> None:
    assert _dirty(tmp_path) is False


def test_modified_tracked_file_is_dirty(repo: Path, tmp_path: Path) -> None:
    (repo / "src.py").write_text("x = 2\n")
    assert _dirty(tmp_path) is True


def test_untracked_file_outside_results_is_dirty(repo: Path, tmp_path: Path) -> None:
    (repo / "new.py").write_text("y = 1\n")
    assert _dirty(tmp_path) is True


def test_changes_under_results_do_not_count(repo: Path, tmp_path: Path) -> None:
    (repo / "results" / "a.json").write_text('{"v": 1}\n')
    (repo / "results" / "b.json").write_text("{}\n")
    assert _dirty(tmp_path) is False


def test_real_manifest_carries_a_bool(tmp_path: Path) -> None:
    """On the CAR-Park checkout itself the field is a bool (git is available in development)."""
    assert isinstance(_dirty(tmp_path), bool)
