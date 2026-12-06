"""Mandatory test: "Capacidad variable" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_variable_capacity() -> None:
    """Variable capacity (spec § "Pruebas de corrección del código").

    If the total number of spaces K of a series changes, the normalisation uses the K in
    force at each instant.
    """
    raise NotImplementedError
