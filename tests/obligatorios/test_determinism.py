"""Mandatory test: "Determinismo" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_determinism() -> None:
    """Determinism (spec § "Pruebas de corrección del código").

    With the same data and seeds, repeating the selector yields exactly the same
    decisions.
    """
    raise NotImplementedError
