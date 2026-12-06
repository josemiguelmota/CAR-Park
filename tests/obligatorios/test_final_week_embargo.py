"""Mandatory test: "Prueba final intacta" (spec § "Pruebas de corrección del código")."""

import pytest


@pytest.mark.obligatorio
@pytest.mark.xfail(strict=True, reason="not implemented yet")
def test_final_week_embargo() -> None:
    """Final test untouched (spec § "Pruebas de corrección del código").

    The code refuses to read the week of 16 to 22 February 2027 unless an explicit
    final-evaluation option is given, and records every access. Concretely: any read by
    carpark.data of an instant t in [2027-02-16 00:00, 2027-02-23 00:00) Europe/Madrid
    raises EmbargoError unless final_eval=True; every access is
    appended to results/embargo_access.log.
    """
    raise NotImplementedError
