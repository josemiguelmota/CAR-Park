"""Smoke test: the package and all its subpackages import."""

import importlib

import pytest

SUBPACKAGES = [
    "data",
    "quality",
    "degrade",
    "models",
    "selector",
    "calib",
    "abstain",
    "eval",
    "live",
]


def test_import_carpark() -> None:
    import carpark

    assert carpark.__version__ == "0.0.0"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_import_subpackage(name: str) -> None:
    importlib.import_module(f"carpark.{name}")
