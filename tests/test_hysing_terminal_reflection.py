import numpy as np
import pytest

from scripts.verify_hysing_terminal_reflection import error_budget


def test_shared_asymmetry_is_removed_only_from_solver():
    reference = np.array([[.75, .25]])
    gas = np.array([[1., .5]])
    result = error_budget(gas, reference, .5)
    assert result["odd_m2"] == 0
    assert result["even_m2"] == pytest.approx(.03125)
    assert result["symmetrized_solver_error_m2"] == pytest.approx(.0625)


def test_opposite_reflection_errors():
    result = error_budget(np.array([[1., 0.]]), np.array([[0., 1.]]), .5)
    assert result["even_m2"] == 0.
    assert result["odd_m2"] == pytest.approx(.5)
    assert result["symmetrized_solver_error_m2"] == pytest.approx(.125)
