"""Mandatory test: "Sin fugas de información" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_no_leakage() -> None:
    """No information leakage (spec § "Pruebas de corrección del código").

    Altering all data after an instant t must leave every prediction and every decision
    made up to t unchanged, bit for bit.
    """
    raise NotImplementedError
