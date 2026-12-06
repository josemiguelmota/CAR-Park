"""Mandatory test: "Predicción en vivo verificable" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_live_prediction_verifiable() -> None:
    """Verifiable live prediction (spec § "Pruebas de corrección del código").

    Every live prediction is stored with its timestamp and its hash before the
    observation it predicts arrives.
    """
    raise NotImplementedError
