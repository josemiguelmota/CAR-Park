"""Mandatory test: "Figuras reproducibles" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_reproducible_figures() -> None:
    """Reproducible figures (spec § "Pruebas de corrección del código").

    A single command regenerates every table and figure of the manuscript from the raw
    data.
    """
    raise NotImplementedError
