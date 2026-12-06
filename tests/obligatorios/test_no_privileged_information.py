"""Mandatory test: "Sin información privilegiada" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_no_privileged_information() -> None:
    """No privileged information (spec § "Pruebas de corrección del código").

    The fault simulator never hands CAR-Park the mask of what it has altered. Only the
    perfect detector, evaluated separately, receives it.
    """
    raise NotImplementedError
