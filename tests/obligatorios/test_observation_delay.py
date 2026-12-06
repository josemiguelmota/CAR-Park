"""Mandatory test: "Retraso de las observaciones" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_observation_delay() -> None:
    """Observation delay (spec § "Pruebas de corrección del código").

    No loss may enter R, U, q-bar or the calibration before its outcome has been
    observed, i.e. before t + h.
    """
    raise NotImplementedError
