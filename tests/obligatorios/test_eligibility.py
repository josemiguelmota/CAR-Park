"""Mandatory test: "Elegibilidad" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_eligibility() -> None:
    """Eligibility (spec § "Pruebas de corrección del código").

    No model predicts for the selector before meeting its minimum context and minimum
    history, and no model can be selected with fewer than n_min losses.
    """
    raise NotImplementedError
